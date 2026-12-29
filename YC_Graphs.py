import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def new_times(max_years=1):
    max_years = float(max_years)
    regular_times = np.arange(0.1, max_years, 0.1)
    return np.concatenate(([0.01], regular_times, [max_years]))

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


def parameter_a_error_plotly(
    sweep_df,
    default_a=0.2,
    column="RMSE",
    title="NSS calibration RMSE vs age factor a",
    yaxis_title="RMSE",
):
    fig = go.Figure(
        go.Scatter(
            x=sweep_df["a"],
            y=sweep_df[column],
            mode="lines+markers",
            name=column,
            hovertemplate=f"a: %{{x:.3f}}<br>{column}: %{{y:.6f}}<extra></extra>",
        )
    )
    fig.add_vline(
        x=default_a,
        line_dash="dash",
        line_color="gray",
        annotation_text=f"default a={default_a}",
        annotation_position="top right",
    )
    fig.update_layout(
        title=title,
        xaxis_title="a",
        yaxis_title=yaxis_title,
        hovermode="closest",
        height=650,
        yaxis={"tickformat": ".4f"},
    )
    return fig


def maturity_trend_plotly(data, maturity_date):
    fig = go.Figure(
        go.Scatter(
            x=data["trade_date"],
            y=data["rate"],
            mode="markers",
            marker={
                "size": 9,
                "color": data["notional"],
                "colorscale": "Viridis",
                "showscale": True,
                "colorbar": {"title": "Notional"},
            },
            customdata=data[["days_passed", "notional"]].to_numpy(),
            hovertemplate=(
                "Trade date: %{x|%Y-%m-%d}<br>"
                "Rate: %{y:.4f}%<br>"
                "Days passed: %{customdata[0]}<br>"
                "Notional: %{customdata[1]:,.2f}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=f"Yields for maturity {maturity_date:%Y-%m-%d}",
        xaxis_title="Trade date",
        yaxis_title="Yield",
        hovermode="closest",
        height=650,
        yaxis={"tickformat": ".2f", "ticksuffix": "%"},
    )
    return fig
