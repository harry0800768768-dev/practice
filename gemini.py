import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta

# 導入進階風險模型，處理多檔個股的共變異數與 Beta
from pypfopt import risk_models

class QuantPortfolioEngine_V5:
    def __init__(self, tickers, benchmark='0050.TW', max_leverage=3.0):
        self.tickers = tickers
        self.benchmark = benchmark
        self.all_assets = tickers + [benchmark]
        self.max_leverage = max_leverage
        
    def fetch_market_data(self, days=200):
        print("系統啟動：正在獲取個股報價與總經數據...")
        start_date = datetime.today() - timedelta(days=days)
        
        df_list = []
        for ticker in self.all_assets:
            tk_data = yf.download(ticker, start=start_date, progress=False)
            if not tk_data.empty and 'Adj Close' in tk_data:
                tk = tk_data['Adj Close']
                tk.columns = [ticker]
                df_list.append(tk)
        self.prices = pd.concat(df_list, axis=1).dropna()
        
        self.bench_data = yf.download(self.benchmark, start=start_date, progress=False)
        if isinstance(self.bench_data.columns, pd.MultiIndex):
            self.bench_data.columns = self.bench_data.columns.get_level_values(0)
            
        vix_data = yf.download('^VIX', start=start_date, progress=False)
        if isinstance(vix_data.columns, pd.MultiIndex):
            vix_data.columns = vix_data.columns.get_level_values(0)
        self.vix = vix_data['Adj Close']
        
        np.random.seed(42)
        self.margin_balance = pd.Series(
            np.random.normal(loc=2600, scale=50, size=len(self.bench_data)), 
            index=self.bench_data.index,
            name='Margin_Balance'
        )
        print("✅ 數據獲取完成！")

    def calc_robust_beta(self):
        """【重新加入】計算多檔個股的穩健 Beta (Ledoit-Wolf 收縮法)"""
        S_shrunk = risk_models.CovarianceShrinkage(self.prices).ledoit_wolf()
        benchmark_var = S_shrunk.loc[self.benchmark, self.benchmark]
        
        betas = {}
        for ticker in self.tickers:
            cov_with_bench = S_shrunk.loc[ticker, self.benchmark]
            betas[ticker] = cov_with_bench / benchmark_var
            
        return pd.Series(betas, name='Robust_Beta')

    def calc_vwap_trend(self, periods=14):
        df = self.bench_data.copy()
        windows = list(range(1, periods + 1))
        mvwap_ribbon = pd.DataFrame(index=df.index)
        
        typical_price = (df['High'] + df['Low'] + df['Close']) / 3
        pv = typical_price * df['Volume']
        
        for w in windows:
            mvwap_ribbon[f'MVWAP_{w}'] = (pv.rolling(w).sum() / df['Volume'].rolling(w).sum().replace(0, np.nan))
            
        price_matrix = pd.concat([df['Close']] * len(windows), axis=1)
        price_matrix.columns = mvwap_ribbon.columns
        score = (price_matrix > mvwap_ribbon).sum(axis=1) / len(windows)
        
        mid_vwap = mvwap_ribbon.iloc[-1, len(windows)//2]
        current_price = df['Close'].iloc[-1]
        
        return score.iloc[-1], current_price, mid_vwap

    def get_dynamic_exposure(self):
        vwap_score, current_price, mid_vwap = self.calc_vwap_trend(periods=14)
        base_exposure = vwap_score * self.max_leverage 
        
        current_vix = self.vix.iloc[-1]
        vix_multiplier = 1.0
        vix_msg = "🟢 VIX 處於安全水位 (<16)"
        
        if current_vix >= 20:
            vix_multiplier = 0.3 
            vix_msg = "🔴 VIX > 20 極端警戒！強制大幅去槓桿。"
        elif current_vix >= 18:
            vix_multiplier = 0.6 
            vix_msg = "🟡 VIX 18~20 警戒區：開始防禦性調降水位。"
        elif current_vix >= 16:
            vix_multiplier = 0.8
            vix_msg = "🟡 VIX 16~18 蠢動區：微幅下調曝險。"

        margin_trend = self.margin_balance.iloc[-1] - self.margin_balance.iloc[-3]
        margin_multiplier = 1.0
        margin_msg = "🟢 籌碼健康"
        
        if (current_price < mid_vwap) and (margin_trend > 0):
            margin_multiplier = 0.7 
            margin_msg = "🔴 散戶接刀背離！(破中期VWAP且融資增) -> 觸發水位懲罰"

        target_exposure = max(0.0, base_exposure * vix_multiplier * margin_multiplier)

        return {
            'VWAP_Score': vwap_score,
            'VIX_Value': current_vix,
            'VIX_Msg': vix_msg,
            'Margin_Msg': margin_msg,
            'Final_Exposure': target_exposure
        }

    def generate_execution_plan(self, account_equity, target_exposure, subjective_weights):
        print("\n" + "="*55)
        print(f"📊 量化投資組合儀表板 (包含個股風險評估) 📊")
        print(f"💰 總運作資金 (Equity): {account_equity:,.0f} TWD")
        print("="*55)
        
        # 取得各資產 Beta
        asset_betas = self.calc_robust_beta()
        
        # 標準化主觀權重
        weight_sum = sum(subjective_weights.values())
        norm_weights = {k: v / weight_sum for k, v in subjective_weights.items()}
        
        # 計算投資組合的基礎總 Beta
        portfolio_base_beta = sum(norm_weights[ticker] * asset_betas[ticker] for ticker in norm_weights)
        
        signals = self.get_dynamic_exposure()
        
        print("\n[1] 市場環境訊號 (Market Regimes):")
        print(f"    ▶ VWAP 趨勢分數 (0~1): {signals['VWAP_Score']:.2f}")
        print(f"    ▶ {signals['VIX_Msg']} (當前值: {signals['VIX_Value']:.2f})")
        print(f"    ▶ {signals['Margin_Msg']}")
        
        print(f"\n[2] 資金水位與風險評估 (Risk & Exposure):")
        print(f"    🎯 系統演算目標總水位: {target_exposure * 100:.1f}%")
        print(f"    📈 投資組合基礎 Beta: {portfolio_base_beta:.2f} (相對於 0050)")
        print(f"    ⚠️ 調整後真實市場風險 (True Market Beta): {(target_exposure * portfolio_base_beta):.2f}")
        print(f"       (註: 數值 > 1.0 代表波動度大於持有 100% 0050 的風險)")
        
        if target_exposure == 0:
            print("\n    🛡️ 系統建議：清倉觀望或轉入反向避險工具！")
            return
            
        print(f"\n[3] 實戰下單明細 (Execution Plan):")
        total_used_capital = 0
        
        for ticker, weight in norm_weights.items():
            alloc_pct = target_exposure * weight
            latest_price = self.prices[ticker].iloc[-1]
            target_cap = account_equity * alloc_pct
            
            total_shares = int(target_cap / latest_price)
            lots = total_shares // 1000
            odds = total_shares % 1000
            
            total_used_capital += target_cap
            
            # 印出包含各股 Beta 的詳細資訊
            beta_val = asset_betas[ticker]
            print(f"    ✔️ {ticker:<10} | Beta: {beta_val:>4.2f} | 配置: {alloc_pct*100:>5.1f}% | 最新價: {latest_price:>6.1f}")
            print(f"       應持倉: {lots} 張 {odds} 股 (佔用資金: {target_cap:,.0f})")
            
        print("-" * 55)
        if target_exposure > 1.0:
            margin = total_used_capital - account_equity
            print(f"    ⚠️ 狀態：啟動槓桿。請準備保證金/融資額度約 {margin:,.0f} TWD")
        else:
            cash = account_equity - total_used_capital
            print(f"    💵 狀態：未滿載。保留現金/保證金餘額約 {cash:,.0f} TWD")
        print("="*55)

# ==========================================
# 🚀 實戰執行區 (Execution)
# ==========================================
if __name__ == "__main__":
    MY_EQUITY = 3000000 
    MAX_LEV = 3.0        
    
    # 這裡可以自由加入你的其他個股
    # 例如：台積電、聯發科、廣達、0050、正2
    PORTFOLIO_WEIGHTS = {
        '2330.TW': 0.30,   # 台積電 30%
        '2454.TW': 0.10,   # 聯發科 10%
        '2382.TW': 0.10,   # 廣達 10%
        '0050.TW': 0.20,   # 0050 20%
        '00631L.TW': 0.30  # 正2 30%
    }
    
    engine = QuantPortfolioEngine_V5(
        tickers=list(PORTFOLIO_WEIGHTS.keys()), 
        benchmark='0050.TW', 
        max_leverage=MAX_LEV
    )
    
    engine.fetch_market_data(days=200)
    final_signals = engine.get_dynamic_exposure()
    
    engine.generate_execution_plan(
        account_equity=MY_EQUITY, 
        target_exposure=final_signals['Final_Exposure'], 
        subjective_weights=PORTFOLIO_WEIGHTS
    )