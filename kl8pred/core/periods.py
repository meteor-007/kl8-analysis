"""期号解析：处理官方跨年改号（如 2026 年末预测记为 2026352，实际开奖为 2027001）。

规则：留痕期号 P 若不在数据中，则回退为「生成留痕时数据截止期之后的第一期开奖」。
这样无论官方是否按年重新编号（2026→2027 且序号从 001 重排），都能对上真实开奖。
"""

def resolve_forecast_period(period, data_upto, periods):
    ps = [int(p) for p in periods]
    period = int(period)
    if period in ps:
        return period
    if data_upto is None:
        return None
    after = [p for p in ps if p > int(data_upto)]
    return min(after) if after else None
