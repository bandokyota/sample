# -*- coding: utf-8 -*-
"""
表面筋電図(sEMG)データを周波数解析し、筋疲労を評価するプログラム
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import fft

# --- 1. 定数設定 ---
SAMPLING_RATE = 2000  # サンプリング周波数 (Hz)
DURATION = 30         # データ長 (秒)
SEGMENT_DURATION = 1  # セグメントの長さ (秒)
OVERLAP_RATIO = 0.5   # オーバーラップ率

# --- 2. サンプルsEMGデータ生成 ---
def generate_fatigue_semg(duration, fs):
    """
    筋疲労を模したsEMGデータを生成する
    時間とともに周波数が低下する信号を生成
    """
    print("Generating sample sEMG data...")
    t = np.linspace(0, duration, int(duration * fs), endpoint=False)

    # 1. 筋疲労がない状態の信号 (比較的高周波: 80-150Hz)
    nyquist = 0.5 * fs
    sos_high = signal.butter(4, [80/nyquist, 150/nyquist], btype='band', output='sos')
    noise_high = np.random.randn(len(t))
    signal_high = signal.sosfilt(sos_high, noise_high)

    # 2. 筋疲労がある状態の信号 (比較的低周波: 30-80Hz)
    sos_low = signal.butter(4, [30/nyquist, 80/nyquist], btype='band', output='sos')
    noise_low = np.random.randn(len(t))
    signal_low = signal.sosfilt(sos_low, noise_low)

    # 3. 時間の経過とともに高周波から低周波へ移行させるためのクロスフェード
    fade_out = np.linspace(1, 0, len(t))**2
    fade_in = np.linspace(0, 1, len(t))**2

    fatigue_signal = signal_high * fade_out + signal_low * fade_in

    # 4. 全体に広帯域のノイズ(20-500Hz)を少し加える
    sos_bandpass = signal.butter(4, [20/nyquist, 500/nyquist], btype='band', output='sos')
    base_noise = np.random.randn(len(t)) * 0.2 # 背景ノイズの振幅

    final_signal = fatigue_signal + signal.sosfilt(sos_bandpass, base_noise)

    print("Data generation complete.")
    return final_signal

# --- 3. 周波数解析 (MDF/MNF) ---
def calculate_mdf_mnf(segment, fs):
    """
    単一セグメントのMDFとMNFを計算する
    """
    # スペクトル解析のため、ハニング窓を適用
    window = np.hanning(len(segment))
    segment_windowed = segment * window

    # パワースペクトル密度(PSD)を計算
    n = len(segment_windowed)
    if n == 0:
        return None, None

    yf = fft(segment_windowed)
    # 正の周波数領域のみ取得し、パワー（振幅の2乗）を計算
    # 振幅をパワーに変換し、直流成分を除いた片側スペクトルに合わせてスケール調整
    psd = (2.0/n) * np.abs(yf[1:n//2])**2
    xf = np.fft.fftfreq(n, 1/fs)[1:n//2]

    # 総パワーを計算
    total_power = np.sum(psd)
    if total_power < 1e-10: # ほぼゼロの場合
        return None, None

    # MNF (平均周波数) の計算
    mnf = np.sum(xf * psd) / total_power

    # MDF (中央値周波数) の計算
    cumulative_power = np.cumsum(psd)
    # 総パワーの50%を超える最初のインデックスを見つける
    try:
        mdf_index = np.where(cumulative_power >= total_power / 2)[0][0]
        mdf = xf[mdf_index]
    except IndexError:
        return mnf, None # MDFが計算できない稀なケースへの対応

    return mdf, mnf

# --- 4. メイン処理 ---
def main():
    """
    メインの分析処理
    """
    # データを生成
    semg_signal = generate_fatigue_semg(DURATION, SAMPLING_RATE)

    # セグメント分割
    segment_length = int(SEGMENT_DURATION * SAMPLING_RATE)
    hop_length = int(segment_length * (1 - OVERLAP_RATIO))
    num_segments = int(np.floor((len(semg_signal) - segment_length) / hop_length)) + 1

    mdf_values = []
    mnf_values = []
    time_axis = []

    print(f"Analyzing {num_segments} segments...")
    for i in range(num_segments):
        start = i * hop_length
        end = start + segment_length
        segment = semg_signal[start:end]

        # 解析実行
        mdf, mnf = calculate_mdf_mnf(segment, SAMPLING_RATE)

        if mdf is not None and mnf is not None:
            mdf_values.append(mdf)
            mnf_values.append(mnf)
            time_axis.append(start / SAMPLING_RATE)

    # --- 5. 結果の可視化 ---
    print("Plotting results...")

    if not mdf_values or not mnf_values:
        print("No data to plot.")
        return

    # Use English for plot labels to ensure portability across environments
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(3, 1, figsize=(12, 15))
    fig.suptitle('sEMG Muscle Fatigue Analysis', fontsize=16)

    # 1. Generated sEMG Signal
    time_vector = np.linspace(0, DURATION, len(semg_signal), endpoint=False)
    axes[0].plot(time_vector, semg_signal, lw=0.8)
    axes[0].set_title('Generated sEMG Signal')
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel('Amplitude')
    axes[0].grid(True)
    axes[0].set_xlim(0, DURATION)

    # 2. MDF and MNF Trend over Time
    axes[1].plot(time_axis, mdf_values, 'o-', label='MDF (Median Frequency)')
    axes[1].plot(time_axis, mnf_values, 's-', label='MNF (Mean Frequency)')
    axes[1].set_title('MDF and MNF Trend over Time')
    axes[1].set_xlabel('Time (s)')
    axes[1].set_ylabel('Frequency (Hz)')
    axes[1].legend()
    axes[1].grid(True)

    # 3. Power Spectrum Comparison (First vs. Last Segment)
    window = np.hanning(segment_length)

    # First segment
    segment_first = semg_signal[0:segment_length]
    yf_first = fft(segment_first * window)
    psd_first = (2.0/segment_length) * np.abs(yf_first[1:segment_length//2])**2
    xf = np.fft.fftfreq(segment_length, 1/SAMPLING_RATE)[1:segment_length//2]

    # Last segment
    last_segment_start = (num_segments - 1) * hop_length
    segment_last = semg_signal[last_segment_start : last_segment_start + segment_length]
    yf_last = fft(segment_last * window)
    psd_last = (2.0/segment_length) * np.abs(yf_last[1:segment_length//2])**2

    axes[2].plot(xf, psd_first, label=f'First Segment (t=0s)')
    axes[2].plot(xf, psd_last, label=f'Last Segment (t={time_axis[-1]:.1f}s)')
    axes[2].set_title('Power Spectral Density Comparison')
    axes[2].set_xlabel('Frequency (Hz)')
    axes[2].set_ylabel('Power')
    axes[2].legend()
    axes[2].grid(True)
    axes[2].set_xlim(0, 250)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig("semg_fatigue_analysis.png")
    print("Analysis plot saved to semg_fatigue_analysis.png")
    # plt.show() # Commented out for non-GUI environments

if __name__ == '__main__':
    main()
