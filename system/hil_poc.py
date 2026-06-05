import argparse
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

import torch
from torch.utils.data import DataLoader

from utils.data_utils import read_client_data


@dataclass
class LLMRuntimeConfig:
    model_name: str = "distilbert-base-uncased"
    task: str = "text-classification"
    device: str = "cpu"
    max_batch_size: int = 8


class LocalLLM:
    def __init__(self, config: LLMRuntimeConfig):
        self.config = config
        self.pipeline = None
        self._init_pipeline()

    def _init_pipeline(self) -> None:
        try:
            from transformers import pipeline

            device_id = 0 if self.config.device.startswith("cuda") else -1
            self.pipeline = pipeline(
                self.config.task,
                model=self.config.model_name,
                device=device_id,
            )
        except Exception as exc:
            print(f"[WARN] Falling back to mock LLM: {exc}")
            self.pipeline = None

    def infer(self, batch_text: Sequence[str]) -> List[Dict[str, Any]]:
        if self.pipeline is None:
            # Deterministic mock scores for quick PoC with no external deps.
            return [
                {"label": "SAFE", "score": 0.95 - 0.05 * ((idx % 5) - 2) ** 2}
                for idx, _ in enumerate(batch_text)
            ]
        with torch.inference_mode():
            outputs = self.pipeline(batch_text, truncation=True, padding=True)
            if isinstance(outputs, dict):
                outputs = [outputs]
            return outputs


@dataclass
class TriggerStrategy:
    confidence_threshold: float = 0.7

    def should_trigger(self, confidence: float) -> bool:
        return confidence < self.confidence_threshold


@dataclass
class UploadSampler:
    max_upload: int = 10

    def sample(self, triggered: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if len(triggered) <= self.max_upload:
            return triggered
        return triggered[: self.max_upload]

@dataclass
class ClientMetrics:
    client_id: int
    processed: int
    triggered: int
    upload_count: int
    throughput: float
    confidences: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "client_id": self.client_id,
            "processed": self.processed,
            "triggered": self.triggered,
            "upload_count": self.upload_count,
            "throughput": self.throughput,
            "avg_confidence": statistics.mean(self.confidences)
            if self.confidences
            else 0.0,
        }


class HILLClient:
    def __init__(
        self,
        dataset: str,
        client_id: int,
        batch_size: int,
        llm: LocalLLM,
        trigger: TriggerStrategy,
        sampler: UploadSampler,
        few_shot: Optional[int] = None,
        max_samples: Optional[int] = None,
    ):
        self.dataset = dataset
        self.client_id = client_id
        self.batch_size = batch_size
        self.llm = llm
        self.trigger = trigger
        self.sampler = sampler
        self.few_shot = few_shot
        self.max_samples = max_samples

    def _load_stream(self) -> Iterable:
        data = read_client_data(
            dataset=self.dataset,
            idx=self.client_id,
            is_train=True,
            few_shot=self.few_shot,
        )
        return DataLoader(data, batch_size=self.batch_size, shuffle=False, drop_last=False)

    @staticmethod
    def _batch_to_text(batch: Any) -> List[str]:
        if isinstance(batch, dict):
            if "x" in batch:
                return [str(item) for item in batch["x"]]
        if isinstance(batch, (list, tuple)):
          if batch and isinstance(batch[0], (list, tuple)):
              result = []
              for sublist in batch:
                  if isinstance(sublist, (list, tuple)):
                      result.extend(str(item) for item in sublist)
                  else:
                      result.append(str(sublist))
              return result
          else:
              return [str(item) for item in batch]
        return [str(batch)]
    
        

    def run_screening(self) -> ClientMetrics:
        dataloader = self._load_stream()
        confidences: List[float] = []
        triggered_records: List[Dict[str, Any]] = []
        processed = 0

        start = time.perf_counter()
        for batch in dataloader:
            text_inputs = self._batch_to_text(batch)
            if self.max_samples and processed >= self.max_samples:
                break
            remaining = None
            if self.max_samples:
                remaining = self.max_samples - processed
                text_inputs = text_inputs[:remaining]
            outputs = self.llm.infer(text_inputs)
            for raw_text, result in zip(text_inputs, outputs):
                score = float(result.get("score", 0.0))
                confidences.append(score)
                record = {
                    "text": raw_text,
                    "label": result.get("label", "UNKNOWN"),
                    "score": score,
                }
                if self.trigger.should_trigger(score):
                    triggered_records.append(record)
            processed += len(text_inputs)
        elapsed = time.perf_counter() - start
        throughput = processed / elapsed if elapsed > 0 else 0.0
        uploads = self.sampler.sample(triggered_records)
        metrics = ClientMetrics(
            client_id=self.client_id,
            processed=processed,
            triggered=len(triggered_records),
            upload_count=len(uploads),
            throughput=throughput,
            confidences=confidences,
        )
        return metrics


class HILPoCRunner:
    def __init__(
        self,
        dataset: str,
        client_ids: Sequence[int],
        llm_cfg: LLMRuntimeConfig,
        trigger_cfg: TriggerStrategy,
        sampler_cfg: UploadSampler,
        batch_size: int = 4,
        few_shot: Optional[int] = None,
        max_samples: Optional[int] = 128,
    ):
        self.dataset = dataset
        self.client_ids = client_ids
        self.llm_cfg = llm_cfg
        self.trigger_cfg = trigger_cfg
        self.sampler_cfg = sampler_cfg
        self.batch_size = batch_size
        self.few_shot = few_shot
        self.max_samples = max_samples

    def run(self) -> List[ClientMetrics]:
        llm = LocalLLM(self.llm_cfg)
        metrics: List[ClientMetrics] = []
        for client_id in self.client_ids:
            client = HILLClient(
                dataset=self.dataset,
                client_id=client_id,
                batch_size=self.batch_size,
                llm=llm,
                trigger=self.trigger_cfg,
                sampler=self.sampler_cfg,
                few_shot=self.few_shot,
                max_samples=self.max_samples,
            )
            metrics.append(client.run_screening())
        return metrics

    @staticmethod
    def summarize(metrics: Sequence[ClientMetrics]) -> Dict[str, Any]:
        if not metrics:
            return {}
        agg_conf = [score for m in metrics for score in m.confidences]
        trigger_rate = (
            sum(m.triggered for m in metrics) / sum(m.processed for m in metrics)
            if sum(m.processed for m in metrics)
            else 0.0
        )
        upload_rate = (
            sum(m.upload_count for m in metrics) / sum(m.triggered for m in metrics)
            if sum(m.triggered for m in metrics)
            else 0.0
        )
        return {
            "clients": len(metrics),
            "avg_throughput": statistics.mean(m.throughput for m in metrics),
            "median_throughput": statistics.median(m.throughput for m in metrics),
            "avg_confidence": statistics.mean(agg_conf) if agg_conf else 0.0,
            "confidence_std": statistics.pstdev(agg_conf) if len(agg_conf) > 1 else 0.0,
            "trigger_rate": trigger_rate,
            "upload_rate_given_trigger": upload_rate,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Human-in-the-loop PoC runner")
    parser.add_argument("--dataset", type=str, default="sent140")
    parser.add_argument("--clients", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_samples", type=int, default=64)
    parser.add_argument("--few_shot", type=int, default=None)
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--confidence_threshold", type=float, default=0.7)
    parser.add_argument("--max_upload", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    llm_cfg = LLMRuntimeConfig(
        model_name=args.model_name,
        device=args.device,
    )
    trigger_cfg = TriggerStrategy(confidence_threshold=args.confidence_threshold)
    sampler_cfg = UploadSampler(max_upload=args.max_upload)
    runner = HILPoCRunner(
        dataset=args.dataset,
        client_ids=args.clients,
        llm_cfg=llm_cfg,
        trigger_cfg=trigger_cfg,
        sampler_cfg=sampler_cfg,
        batch_size=args.batch_size,
        few_shot=args.few_shot,
        max_samples=args.max_samples,
    )
    metrics = runner.run()
    for m in metrics:
        print(m.to_dict())
    summary = runner.summarize(metrics)
    print("=== Aggregate summary ===")
    print(summary)


if __name__ == "__main__":
    main()
