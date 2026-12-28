import math
from pybit.unified_trading import HTTP


class BybitClient:
    """Bybit V5 Linear perpetual execution client with attached Take-Profit and Stop-Loss orders."""

    def __init__(self, api_key: str, api_secret: str, demo: bool = True) -> None:
        self.http = HTTP(demo=demo, api_key=api_key, api_secret=api_secret)

    def get_usdt_equity(self) -> float:
        res = self.http.get_wallet_balance(accountType='UNIFIED', coin='USDT')
        coins = res['result']['list'][0]['coin']
        return next((float(c['equity']) for c in coins if c['coin'] == 'USDT'), 0.0)

    def get_instrument_rules(self, symbol: str) -> dict:
        res = self.http.get_instruments_info(category='linear', symbol=symbol)
        item = res['result']['list'][0]
        return {
            'qty_step': float(item['lotSizeFilter']['qtyStep']),
            'min_qty': float(item['lotSizeFilter']['minOrderQty']),
            'tick_size': float(item['priceFilter']['tickSize']),
        }

    def get_open_position(self, symbol: str) -> dict | None:
        res = self.http.get_positions(category='linear', symbol=symbol)
        for p in res['result']['list']:
            if float(p['size']) > 0:
                return {
                    'side': p['side'],
                    'size': float(p['size']),
                    'entry': float(p['avgPrice']),
                    'pnl': float(p['unrealisedPnl']),
                }
        return None

    @staticmethod
    def _format_step(value: float, step: float) -> str:
        decimals = max(0, -int(round(math.log10(step))))
        rounded = math.floor(value / step) * step
        return f'{rounded:.{decimals}f}'

    def open_order(
        self,
        symbol: str,
        side: int,
        notional_usdt: float,
        price: float,
        tp_pct: float,
        sl_pct: float,
    ) -> dict:
        rules = self.get_instrument_rules(symbol)
        qty_str = self._format_step(notional_usdt / price, rules['qty_step'])
        if float(qty_str) < rules['min_qty']:
            raise ValueError(f'Order qty {qty_str} is below minimum lot {rules["min_qty"]}')

        tp_price = price * (1.0 + tp_pct) if side == 1 else price * (1.0 - tp_pct)
        sl_price = price * (1.0 - sl_pct) if side == 1 else price * (1.0 + sl_pct)

        tp_str = self._format_step(tp_price, rules['tick_size'])
        sl_str = self._format_step(sl_price, rules['tick_size'])

        self.http.place_order(
            category='linear',
            symbol=symbol,
            side='Buy' if side == 1 else 'Sell',
            orderType='Market',
            qty=qty_str,
            takeProfit=tp_str,
            stopLoss=sl_str,
            tpslMode='Full',
            tpOrderType='Market',
            slOrderType='Market',
        )
        return {'qty': qty_str, 'tp': tp_str, 'sl': sl_str}

    def close_position(self, symbol: str, side_str: str, size: float) -> None:
        qty_str = self._format_step(size, self.get_instrument_rules(symbol)['qty_step'])
        self.http.place_order(
            category='linear',
            symbol=symbol,
            side='Sell' if side_str == 'Buy' else 'Buy',
            orderType='Market',
            qty=qty_str,
            reduceOnly=True,
        )

    def get_last_closed_pnl(self, symbol: str) -> float:
        res = self.http.get_closed_pnl(category='linear', symbol=symbol, limit=1)
        items = res['result']['list']
        return float(items[0]['closedPnl']) if items else 0.0
