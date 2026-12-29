# External Libraries 
from pyinstrument import Profiler
import numpy as np
import pandas as pd
from pandas.tseries.offsets import Day
import scipy
from scipy import stats
from scipy import optimize
import scipy.optimize as sco
import PyCurve as pc
from PyCurve.curve import Curve
from PyCurve.nelson_siegel import NelsonSiegel
from PyCurve.svensson_nelson_siegel import NelsonSiegelAugmented
from datetime import date
import statsmodels.api as sm
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

def new_times(max_years=1):
    max_years = float(max_years)
    regular_times = np.arange(0.1, max_years, 0.1)
    return np.concatenate(([0.01], regular_times, [max_years]))

#Simple Curve time/rate
def plot_curve_safe(self):
    fig, ax = plt.subplots(1)
    fig.suptitle("Yield Curve Term Structure")
    ax.set_xlabel('Time, t')
    ax.set_ylabel('Simulated Asset Price')
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}%'))
    ax.plot(self.get_time, self.get_rate)
    return fig


def plot_curve_plotly(curve, title="Yield Curve Term Structure"):
    return go.Figure(
        go.Scatter(
            x=curve.get_time,
            y=curve.get_rate,
            mode="lines+markers",
            name="Observed Yield",
            hovertemplate="Time: %{x:.3f} years<br>Yield: %{y:.2f}%<extra></extra>",
        )
    ).update_layout(
        title=title,
        xaxis_title="Time (Years)",
        yaxis_title="Yield",
        yaxis={"tickformat": ".2f", "ticksuffix": "%"},
        hovermode="closest",
        height=650,
    )

#Long Term Rate/Time Decay/Hump1/Humpe2/NSS Curve graphs
def plot_model_params_safe(self, curve: Curve, max_years=None) -> None:
    curve_times = np.asarray(curve.get_time, dtype=float)
    valid_times = curve_times[np.isfinite(curve_times)]
    observed_max = float(valid_times.max()) if valid_times.size else 1.0
    max_time = max(1.0, observed_max, float(max_years or 0.0))
    t = np.linspace(0.0, max_time, 1000)
    b0 = np.ones(1000) * self.beta0
    fig = plt.figure(figsize=(12.5, 8))
    fig.suptitle("Nelson Siegel Svensson Parameters")
    #fig.canvas.set_window_title('Nelson Siegel Svensson Parameters')
    ax1 = fig.add_subplot(212)
    #ax1.plot(t, self.d_rate(t))
    #ax1.scatter(t, curve.get_rate)
    
    ax1.plot(t, self.d_rate(t), c="seagreen", label="Calibrated")
    ax1.scatter(curve.get_time, curve.get_rate, label="Observed")
    plt.legend()
    #plt.show()
    
    #ax1.plot(t, curve.get_rate, c="chocolate", label="Observed")
    ax1.set_xlabel('t, years')
    ax1.set_ylabel('Yield')
    ax1.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}%'))
    ax1.set_title('Nelson Siegel Svensson Model')
    
    ax2 = fig.add_subplot(241)
    ax2.plot(t, b0)
    ax2.set_ylabel('Yield')
    ax2.set_title('Long Term Rate')
    ax3 = fig.add_subplot(242)
    ax3.plot(t, self._time_decay(t))
    ax3.set_title('Time Decay Part')
    ax4 = fig.add_subplot(243)
    ax4.plot(t, self._hump(t))
    ax4.set_title('Hump Part')
    ax5 = fig.add_subplot(244)
    ax5.plot(t, self._second_hump(t))
    ax5.set_title('Second Hump Part')
    return fig


def plot_model_params_plotly(model, curve, max_years=None):
    # Notes:
    # The lower chart compares observed yields with the green calibrated model.
    # The upper charts show long-term, decay, and hump components so unusual
    # curve shapes can be investigated.
    curve_times = np.asarray(curve.get_time, dtype=float)
    valid_times = curve_times[np.isfinite(curve_times)]
    observed_max = float(valid_times.max()) if valid_times.size else 1.0
    max_time = max(1.0, observed_max, float(max_years or 0.0))
    t = np.linspace(0.0, max_time, 1000)
    curve_rates = np.asarray(curve.get_rate, dtype=np.float64)

    def plot_values(values):
        numeric_values = np.asarray(values, dtype=np.float64).reshape(-1)
        return [
            float(value) if np.isfinite(value) else None
            for value in numeric_values
        ]

    time_values = t.astype(np.float64).tolist()
    curve_time_values = curve_times.astype(np.float64).tolist()
    fig = make_subplots(
        rows=2,
        cols=4,
        specs=[[{}, {}, {}, {}], [{"colspan": 4}, None, None, None]],
        subplot_titles=(
            "Long Term Rate",
            "Time Decay Part",
            "Hump Part",
            "Second Hump Part",
            "Nelson Siegel Svensson Model",
        ),
        vertical_spacing=0.12,
    )
    fig.add_trace(
        go.Scatter(
            x=time_values,
            y=plot_values(np.ones_like(t, dtype=np.float64) * float(model.beta0)),
            name="Long Term Rate",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=time_values, y=plot_values(model._time_decay(t)), name="Time Decay"),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(x=time_values, y=plot_values(model._hump(t)), name="Hump"),
        row=1,
        col=3,
    )
    fig.add_trace(
        go.Scatter(x=time_values, y=plot_values(model._second_hump(t)), name="Second Hump"),
        row=1,
        col=4,
    )
    fig.add_trace(
        go.Scatter(
            x=time_values,
            y=plot_values(model.d_rate(t)),
            name="Calibrated",
            line={"color": "seagreen"},
            hovertemplate="Time: %{x:.3f} years<br>Yield: %{y:.2f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=curve_time_values,
            y=plot_values(curve_rates),
            mode="markers",
            name="Observed",
            hovertemplate="Time: %{x:.3f} years<br>Yield: %{y:.2f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.update_layout(
        title="Nelson Siegel Svensson Parameters",
        height=800,
        hovermode="closest",
    )
    fig.update_yaxes(tickformat=".2f", ticksuffix="%")
    return fig

#Regression Graph with +/- STD lines
def regression_curve(self):
    fig, ax = plt.subplots(figsize=(10, 5))
    #fig.suptitle("Raw Data Regression Curve")
    ax.set_title("Raw Data Regression Curve")
    ax.set_xlabel("Years to Maturity")
    ax.set_ylabel("Rate")
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}%'))

    # Actual observed rates
    ax.scatter(
        self["maturity_date"],
        self["rate"],
        s=10,
        label="Observed Rates"
    )

    # Estimated curve (LINEST, Nelson-Siegel, etc.)
    ax.plot(
        self["maturity_date"],
        self["estimated"],
        c="seagreen",
        linewidth=2,
        label="Estimated Curve"
    )
    
    # Estimated curve (LINEST, Nelson-Siegel, etc.)
    ax.plot(
        self["maturity_date"],
        self["std_pos"],
        linestyle='dashed',
        c="gray",
        linewidth=2,
        label="+ Standard Error of Regression"
    )

    # Estimated curve (LINEST, Nelson-Siegel, etc.)
    ax.plot(
        self["maturity_date"],
        self["std_neg"],
        linestyle='dashed',
        c="orange",
        linewidth=2,
        label="- Standard Error of Regression"
    )
    
    ax.legend()
    ax.grid(True, alpha=0.3)
    return fig
    
#Regression Graph with +/- STD lines and removed outliers
def new_regression_curve(self, mod_curve):
    fig, ax = plt.subplots(figsize=(10,5))
    #fig.suptitle("Data Ex-Outliers")
    ax.set_title("Data Ex-Outliers")
    ax.set_xlabel("Years to Maturity")
    ax.set_ylabel("Rate")
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}%'))

    # Actual observed rates
    ax.scatter(
        mod_curve["maturity_date"],
        mod_curve["rate"],
        s=10,
        label="Observed Rates"
    )

    # Estimated curve (LINEST, Nelson-Siegel, etc.)
    ax.plot(
        self["maturity_date"],
        self["estimated"],
        c="seagreen",
        linewidth=2,
        label="Estimated Curve"
    )
    
    # Estimated curve (LINEST, Nelson-Siegel, etc.)
    ax.plot(
        self["maturity_date"],
        self["std_pos"],
        linestyle='dashed',
        c="gray",
        linewidth=2,
        label="+ Standard Error of Regression"
    )

    # Estimated curve (LINEST, Nelson-Siegel, etc.)
    ax.plot(
        self["maturity_date"],
        self["std_neg"],
        linestyle='dashed',
        c="orange",
        linewidth=2,
        label="- Standard Error of Regression"
    )
    
    ax.legend()
    ax.grid(True, alpha=0.3)
    return fig


def regression_curve_plotly(data):
    # Notes:
    # Hovering an observed point shows its rate, trade date, maturity date,
    # and quantity-based notional.
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data["maturity_date"],
            y=data["rate"],
            mode="markers",
            name="Observed Rates",
            customdata=data[["trade_date", "maturity_date", "notional"]].to_numpy(),
            hovertemplate=(
                "Years to maturity: %{x}<br>"
                "Rate: %{y}<br>"
                "Trade date: %{customdata[0]}<br>"
                "years_to_maturity: %{customdata[1]}<br>"
                "Notional: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=data["maturity_date"],
            y=data["estimated"],
            mode="lines",
            name="Estimated Curve",
            hovertemplate="Years to maturity: %{x}<br>Estimated: %{y}<extra></extra>",
        )
    )
    for column, name, color in [
        ("std_pos", "+ Standard Error of Regression", "gray"),
        ("std_neg", "- Standard Error of Regression", "orange"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=data["maturity_date"],
                y=data[column],
                mode="lines",
                name=name,
                line={"dash": "dash", "color": color},
                hovertemplate=f"Years to maturity: %{{x}}<br>{name}: %{{y}}<extra></extra>",
            )
        )
    fig.update_layout(
        title="Raw Data Regression Curve",
        xaxis_title="Years to Maturity",
        yaxis_title="Rate",
        hovermode="closest",
        height=650,
        yaxis={"tickformat": ".2f", "ticksuffix": "%"},
    )
    return fig


def new_regression_curve_plotly(data, filtered_data):
    # Notes:
    # The fitted and error-band lines use the complete regression result.
    # The observed markers come from the retained inlier observations.
    fig = regression_curve_plotly(data)
    fig.data[0].x = filtered_data["maturity_date"]
    fig.data[0].y = filtered_data["rate"]
    fig.data[0].customdata = filtered_data[
        ["trade_date", "maturity_date", "notional"]
    ].to_numpy()
    fig.data[0].name = "Observed Rates (Inliers)"
    fig.update_layout(title="Data Ex-Outliers")
    return fig
def NSS_results(result_df):
    figZ, cx = plt.subplots(1)
    figZ.suptitle("Test Structure")
    cx.set_title("NSS Yield Curve")
    cx.set_xlabel('Time')
    cx.set_ylabel('Yield')
    cx.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}%'))
    cx.scatter(result_df["Time(Years)"], result_df["Rate"])
    #cx.plot(result_df["Time(Years)"], result_df["Rate"], c="seagreen")
    cx.plot(result_df["Time(Years)"], result_df["Rate"])
    return figZ


def NSS_results_plotly(
    result_df,
    curve_name=None,
    max_years=None,
    months_axis=False,
    highlighted_points=None,
):
    # Notes:
    # This chart is generated from the calibrated NSS model rather than
    # directly connecting every source trade. Hovering shows model time and
    # yield at each generated point.
    title = f"{curve_name} Yield Curve" if curve_name else "NSS Yield Curve"
    chart_df = result_df
    if max_years is not None:
        chart_df = chart_df.loc[chart_df["Time(Years)"] <= max_years]
    chart_times = chart_df["Time(Years)"] * (12 if months_axis else 1)
    time_unit = "months" if months_axis else "years"
    xaxis_title = "Time (Months)" if months_axis else "Time (Years)"
    fig = go.Figure(
        go.Scatter(
            x=chart_times,
            y=chart_df["Rate"],
            mode="lines+markers",
            name=title,
            hovertemplate=f"Time: %{{x:.3f}} {time_unit}<br>Rate: %{{y:.6f}}<extra></extra>",
        )
    )
    if highlighted_points is not None and not highlighted_points.empty:
        point_times = highlighted_points["Time(Years)"]
        if max_years is not None:
            point_mask = point_times <= max_years
            point_times = point_times[point_mask]
            point_rates = highlighted_points.loc[point_mask, "Rate"]
        else:
            point_rates = highlighted_points["Rate"]
        fig.add_trace(
            go.Scatter(
                x=point_times * (12 if months_axis else 1),
                y=point_rates,
                mode="markers",
                name="Requested Maturities",
                marker={"color": "red", "size": 10},
                hovertemplate=f"Time: %{{x:.3f}} {time_unit}<br>Rate: %{{y:.6f}}<extra></extra>",
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title="Yield",
        showlegend=False,
        hovermode="closest",
        height=650,
        yaxis={"tickformat": ".2f", "ticksuffix": "%"},
    )
    if months_axis:
        fig.update_xaxes(
            range=[0, 12],
            tickmode="array",
            tickvals=list(range(0, 13)),
            automargin=True,
            ticklabeloverflow="allow",
        )
        fig.update_layout(margin={"r": 40})
    return fig


def comparison_and_bps(Date1,df_table_result):

    ### Modify dates from obj -> str.
    date1 =(pd.to_datetime(Date1).date()).strftime('%Y-%m-%d')
    curve1 = df_table_result.loc[date1]
    maturities = df_table_result.columns.astype(float)

    ### Calculate Change in Yield
    yield_change =  curve1

    ### Create stacked subplot figure
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.7, 0.3],
        subplot_titles=("Yield Curves", "Yield Change")
    )

    ### Yield curve 1
    fig.add_trace(
        go.Scatter(
            x=maturities,
            y=curve1,
            mode="lines+markers",
            name=f"Curve {date1}"
            #name=f"Curve {Date1}"
        ),
        row=1,
        col=1
    )


    # Axis labels
    fig.update_yaxes(title_text="Yield", row=1, col=1)
    fig.update_yaxes(title_text="Change in Yield (bps)", row=2, col=1)
    fig.update_xaxes(title_text="Time (Years)", row=2, col=1)
    fig.update_layout(
        title="Yield Curve Comparison",
        height=700
    )
    return fig
