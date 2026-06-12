import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from config import CLASS_COLORS, CLASS_NAMES

try:
    import plotly.graph_objects as go
except ImportError:
    go = None

try:
    import cv2
except ImportError:
    cv2 = None


def plot_interactive(csv_path, out_html):
    if go is None:
        raise ImportError("plotly is required for interactive HTML plots. Install it or omit --interactive.")
    df = pd.read_csv(csv_path, parse_dates=["date"])
    fig = go.Figure()
    for i, cname in enumerate(CLASS_NAMES):
        col = f'class_{i}_ha'
        if col in df.columns:
            fig.add_trace(go.Scatter(x=df['date'], y=df[col], mode='lines+markers', name=cname))

    fig.update_layout(title='Per-class area over time', xaxis_title='Date', yaxis_title='Area (ha)')
    fig.update_xaxes(rangeslider_visible=True)
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html))
    print('Saved interactive plot to', out_html)


def plot_static(csv_path, out_png):
    df = pd.read_csv(csv_path, parse_dates=["date"])
    plt.figure(figsize=(10,6))
    for i, cname in enumerate(CLASS_NAMES):
        col = f'class_{i}_ha'
        if col in df.columns:
            plt.plot(df['date'], df[col], marker='o', label=cname)
    plt.xlabel('Date')
    plt.ylabel('Area (ha)')
    plt.title('Per-class area over time')
    plt.legend()
    plt.grid(True)
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(str(out_png), dpi=200)
    print('Saved static plot to', out_png)


def plot_growth_rate(csv_path, out_png):
    df = pd.read_csv(csv_path, parse_dates=["date"]).sort_values("date")
    if len(df) < 2:
        raise ValueError("Growth-rate graph needs at least two dated observations.")

    years = df["date"].dt.year + (df["date"].dt.dayofyear - 1) / 365.25
    plt.figure(figsize=(11, 6.5))
    for i, cname in enumerate(CLASS_NAMES):
        col = f"class_{i}_ha"
        if col not in df.columns:
            continue
        values = df[col].astype(float).to_numpy()
        year_delta = np.diff(years)
        area_delta = np.diff(values)
        rate = area_delta / np.maximum(year_delta, 1e-6)
        x = df["date"].iloc[1:]
        color = np.array(CLASS_COLORS[i]) / 255.0
        plt.plot(x, rate, marker="o", linewidth=2, label=cname, color=color)

    plt.axhline(0, color="black", linewidth=0.8)
    plt.xlabel("Date")
    plt.ylabel("Growth rate (ha/year)")
    plt.title("LUCKNOW-URBAN-AI Per-class Growth Rate")
    plt.grid(True, alpha=0.3)
    plt.legend(ncol=2)
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(str(out_png), dpi=300)
    print("Saved growth-rate graph to", out_png)


def colorize_mask(mask, colors=None):
    # mask: 2D numpy array of ints
    if colors is None:
        colors = CLASS_COLORS
    h, w = mask.shape
    out = np.zeros((h,w,3), dtype=np.uint8)
    for k,v in colors.items():
        out[mask==k] = v
    return out


def colorize_change_map(change):
    colors = {
        0: (35, 35, 35),
        1: (230, 30, 45),
        2: (255, 215, 0),
        3: (80, 80, 220),
        4: (255, 140, 0),
        5: (170, 60, 190),
    }
    h, w = change.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for k, v in colors.items():
        out[change == k] = v
    return out


def overlay_mask_on_image(image_path, mask_path, out_path, alpha=0.5):
    if cv2 is None:
        raise ImportError("opencv-python is required for image overlays. Install it or use plotting-only options.")
    img = cv2.imread(str(image_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mask = cv2.imread(str(mask_path), 0)
    if mask is None:
        raise FileNotFoundError(mask_path)
    mask_color = colorize_mask(mask)
    mask_color = cv2.resize(mask_color, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    overlay = (img * (1-alpha) + mask_color * alpha).astype(np.uint8)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print('Saved overlay to', out_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--csv', help='timeseries csv')
    p.add_argument('--interactive', help='output html for interactive plot')
    p.add_argument('--static', help='output png for static plot')
    p.add_argument('--growth-rate', help='output png for all-class growth-rate plot')
    p.add_argument('--overlay-image', help='image path to overlay mask on')
    p.add_argument('--overlay-mask', help='mask path to overlay')
    p.add_argument('--overlay-out', help='output path for overlay image')
    args = p.parse_args()

    if args.csv and args.interactive:
        plot_interactive(args.csv, args.interactive)
    if args.csv and args.static:
        plot_static(args.csv, args.static)
    if args.csv and args.growth_rate:
        plot_growth_rate(args.csv, args.growth_rate)
    if args.overlay_image and args.overlay_mask and args.overlay_out:
        overlay_mask_on_image(args.overlay_image, args.overlay_mask, args.overlay_out)


if __name__ == '__main__':
    main()
