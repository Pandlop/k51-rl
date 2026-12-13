"""K51 indicator port, part 1 (15-minute bars, trend, signals) -- private.

This public copy omits the port: K51 is a personal indicator. Scripts that only need its
feature names still run; anything that recomputes the indicator from bars raises PrivateModule.
"""


class PrivateModule(NotImplementedError):
    pass


def compute(*args, **kwargs):
    raise PrivateModule('The K51 indicator is a personal TradingView script and its Python port is not public.')
