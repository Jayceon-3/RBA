from typing import Type

from flcore.clients.clientpoison import build_poison_client
from flcore.servers.serverrba import RBAServerMixin


class PoisonServerMixin(RBAServerMixin):
    def _get_rba_client_cls(self, base_cls: Type) -> Type:
        if base_cls not in self._rba_client_cache:
            self._rba_client_cache[base_cls] = build_poison_client(base_cls)
        return self._rba_client_cache[base_cls]


def build_poison_server(base_server_cls: Type) -> Type:
    class PoisonServer(PoisonServerMixin, base_server_cls):
        pass

    PoisonServer.__name__ = f"Poison{base_server_cls.__name__}"
    PoisonServer.__qualname__ = PoisonServer.__name__
    PoisonServer.__module__ = base_server_cls.__module__
    return PoisonServer
