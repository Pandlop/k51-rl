"""Check of the K51 port against TradingView exports -- private.

This public copy omits the port: K51 is a personal indicator. Scripts that only need its
feature names still run; anything that recomputes the indicator from bars raises PrivateModule.
"""


class PrivateModule(NotImplementedError):
    pass


def main(*args, **kwargs):
    raise PrivateModule('The K51 indicator is a personal TradingView script and its Python port is not public.')
