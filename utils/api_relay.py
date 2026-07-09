#!/usr/bin/env python3
"""
API中继服务器 — 部署到海外VPS后，本地通过此服务器拉取Binance/Bybit数据

部署:
  ssh user@vps-ip
  pip install flask requests
  python3 relay_server.py --port 8899

本地使用:
  from utils.api_relay import RelayClient
  client = RelayClient("http://vps-ip:8899")
  opts = client.get_bybit_options("ETH")  # 自动拉期权链
"""

import requests, json, os, time, hmac, hashlib
from urllib.parse import urlencode

class RelayClient:
    """通过海外VPS中继访问Binance/Bybit API"""
    
    def __init__(self, relay_url, binance_key=None, binance_secret=None):
        self.relay = relay_url.rstrip('/')
        self.bk = binance_key
        self.bs = binance_secret
        self._session = requests.Session()
        self._session.timeout = 15
    
    def _call(self, endpoint, params=None):
        try:
            r = self._session.get(f"{self.relay}/api/{endpoint}", params=params)
            if r.status_code == 200:
                return r.json()
            return {"error": r.status_code, "msg": r.text[:200]}
        except Exception as e:
            return {"error": str(e)}
    
    # Binance
    def binance_spot(self, symbol="ETHUSDT"):
        return self._call("binance/ticker/price", {"symbol": symbol})
    
    def binance_klines(self, symbol="ETHUSDT", interval="4h", limit=20):
        return self._call("binance/klines", {"symbol": symbol, "interval": interval, "limit": limit})
    
    def binance_funding(self, symbol="ETHUSDT", limit=5):
        return self._call("binance/fundingRate", {"symbol": symbol, "limit": limit})
    
    # Bybit
    def bybit_spot(self, symbol="ETHUSDT"):
        return self._call("bybit/spot", {"symbol": symbol})
    
    def bybit_options_chain(self, base_coin="ETH", expiry=None):
        """拉取Bybit期权链(含IV/Delta/Greeks/OI)"""
        params = {"baseCoin": base_coin}
        if expiry: params["expiry"] = expiry
        return self._call("bybit/options", params)
    
    def bybit_options_expiries(self, base_coin="ETH"):
        """列出所有到期日"""
        return self._call("bybit/expiries", {"baseCoin": base_coin})

    # 一键采集
    def collect_all(self, eth_expiry=None):
        """一键拉取完整数据包"""
        result = {
            "timestamp": int(time.time()*1000),
            "binance": {},
            "bybit": {},
        }
        try:
            result["binance"]["spot"] = self.binance_spot("ETHUSDT")
            result["binance"]["klines_4h"] = self.binance_klines("ETHUSDT", "4h", 20)
            result["binance"]["funding"] = self.binance_funding("ETHUSDT", 3)
        except: pass
        try:
            result["bybit"]["options"] = self.bybit_options_chain("ETH", eth_expiry)
        except: pass
        return result
    

# ===== VPS端服务器 =====
RELAY_SERVER_CODE = '''
from flask import Flask, request, jsonify
import requests, os

app = Flask(__name__)
S = requests.Session()
S.timeout = 10

BINANCE_REST = "https://api.binance.com"
BINANCE_FAPI = "https://fapi.binance.com"
BYBIT = "https://api.bybit.com"

@app.route("/api/binance/<path:endpoint>")
def binance(endpoint):
    args = dict(request.args)
    url = f"{BINANCE_REST}/api/v3/{endpoint}"
    r = S.get(url, params=args)
    return jsonify(r.json()), r.status_code

@app.route("/api/binance/fundingRate")
def binance_funding():
    url = f"{BINANCE_FAPI}/fapi/v1/fundingRate"
    r = S.get(url, params=request.args)
    return jsonify(r.json()), r.status_code

@app.route("/api/bybit/spot")
def bybit_spot():
    url = f"{BYBIT}/v5/market/tickers?category=spot&symbol={request.args.get('symbol','ETHUSDT')}"
    r = S.get(url)
    return jsonify(r.json()), r.status_code

@app.route("/api/bybit/options")
def bybit_options():
    bc = request.args.get("baseCoin", "ETH")
    exp = request.args.get("expiry", "")
    url = f"{BYBIT}/v5/market/tickers?category=option&baseCoin={bc}"
    if exp: url += f"&expDate={exp}"
    r = S.get(url)
    return jsonify(r.json()), r.status_code

@app.route("/api/bybit/expiries")
def bybit_expiries():
    url = f"{BYBIT}/v5/market/instruments-info?category=option&baseCoin={request.args.get('baseCoin','ETH')}"
    r = S.get(url)
    data = r.json()
    expiries = list(set(
        i.get("deliveryTime", "") 
        for i in data.get("result", {}).get("list", [])
    ))
    return jsonify({"expiries": sorted(expiries)})

@app.route("/health")
def health():
    return jsonify({"ok": True})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 8899)))
'''

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--install":
        with open("relay_server.py", "w") as f:
            f.write(RELAY_SERVER_CODE.strip())
        print("✅ relay_server.py 已生成")
        print("  部署: pip install flask requests && python relay_server.py")
    else:
        # 本地测试
        import sys
        relay = sys.argv[1] if len(sys.argv) > 1 else None
        if relay:
            c = RelayClient(relay)
            print(f"连接测试 {relay}:", c._call("health"))
        else:
            print("用法: python api_relay.py <relay_url>")
            print("或: python api_relay.py --install (生成VPS端脚本)")
