"""TECH BLOQUE breadth indicator port -- private.

This public copy omits the port: TECH is a personal indicator. Scripts that only need its
feature names still run; anything that recomputes the indicator from bars raises PrivateModule.
"""


class PrivateModule(NotImplementedError):
    pass

# Feature names (used by src/long/entry_long.py and src/report/horizon_ic.py).
FEATURES = ["tz_blk", "tslope_blk", "tcvd_blk", "tz_spy", "tslope_spy", "tcvd_spy", "tz_vix", "tslope_vix",
            "tinst_pct", "tinst_slope5", "trev_blk", "trev_spy", "trev_vix", "tcon_dir_blk", "tcon_str_blk",
            "tcon_dir_spy", "tcon_str_spy", "tinst_blk", "tinst_spy", "tdiv", "tdiv_bars", "tsig", "tcorr",
            "tprice_net", "tflow_net", "tflow_up", "tflow_dn", "tampw_flow", "tampw_price", "tamp_div",
            "tlead_slope", "tsab", "tdist", "tfuerza", "tconf", "triesgo", "tvix_rev", "tsem_up", "tsem_dn",
            "tdisp", "tblk_ret_bps", "tesc5", "tesc6", "tesc8", "tesc6_min"]

def compute(*args, **kwargs):
    raise PrivateModule('The TECH indicator is a personal TradingView script and its Python port is not public.')
