import numpy as np
import pandas as pd
import plotly.express as px
from PyCurve.curve import Curve
from PyCurve.svensson_nelson_siegel import NelsonSiegelAugmented
import streamlit as st

import YC_Parameters as YC_P
import YC_Graphs as YC_G


def log_regr_analysis(df_calc_1, model, df_LR_FILTER, df_LR_POST):
    # Notes:
    # - The first table is the cleaned data sent into the regression.
    # - The model summary describes how well maturity explains the observed rate.
    # - The Raw Data Regression Curve shows every cleaned observation.
    # - The Data Ex-Outliers graph shows observations retained after filtering.
    ### Preparing data frame for Regression model
    with st.expander("Logarithmic regression data and statistics", expanded=False):
        st.write("Data input in to Logarithmic Regression Model")
        st.write(df_calc_1)

        ### Preparing Regression model
        st.write("Full Logarithmic Regression Analysis")
        st.write(model.summary())
        st.write(f"Residual Standard Error (RSE): {np.sqrt(model.mse_resid)}")

        ### Preparing data frame with Regression model Data
        st.write("Data Pre-filtered with Logarithmic Regression Model Stats")
        st.write(df_LR_FILTER.describe())
    
    ### Logarithmic Regression Graph w/outliers
    st.plotly_chart(
        YC_G.regression_curve_plotly(df_LR_FILTER),
        use_container_width=True,
    )

    ### Logarithmic Regression Graph w/ NO-outliers
    st.plotly_chart(
        YC_G.new_regression_curve_plotly(df_LR_FILTER, df_LR_POST),
        use_container_width=True,
    )


def data_analysis(df_LR_POST):
    # Notes:
    # Values near +1 move together, values near -1 move in opposite directions,
    # and values near 0 have little linear relationship. Correlation does not
    # prove that one field causes another; it is a troubleshooting aid.
    st.write("Data Correlations")
    corr_plot_data = df_LR_POST.select_dtypes(exclude="object").corr()
    st.write(corr_plot_data)
    fig_stats = px.imshow(corr_plot_data, text_auto=True, color_continuous_scale='RdBu', zmin=-1, zmax=1)
    fig_stats.update_layout(height=650)
    st.plotly_chart(fig_stats, use_container_width=True)


def processing_data(df_aged, years):
    st.write("Age-weighted yields by maturity")
    st.dataframe(df_aged.rename_axis("maturity_date"), use_container_width=True)

    maturity_label = "years_to_maturity"
    st.write(f"{maturity_label.replace('_', ' ').title()}/Yields(%)")
    st.dataframe(years.rename_axis(maturity_label), use_container_width=True)
    st.write("Yields(%) stats")
    st.dataframe(years.describe(), use_container_width=True)

    ### Maturity/Yield observations prior to NSS calibration
    fig1 = px.scatter(
        x=years.index,
        y=years.values,
        labels={"x": maturity_label.replace("_", " ").title(), "y": "Yield"},
        title=f"{maturity_label.replace('_', ' ').title()}/Yields(%), prior to NSS calibration",
    )
    fig1.update_traces(
        hovertemplate=f"{maturity_label}: %{{x:.3f}}<br>Yield: %{{y:.2f}}%<extra></extra>"
    )
    fig1.update_layout(
        height=650,
        yaxis={"tickformat": ".2f", "ticksuffix": "%"},
    )
    st.plotly_chart(fig1, use_container_width=True)


def prepare_curve_points(df_grouping, latest_date, max_years, curve_name, a=0.2):
    # Keep only trades inside this curve's maturity range, combine trades with
    # the same maturity, and give newer trades more influence than older ones.
    # This is the curve-specific slice of the shared cleaned data. An empty
    # slice means the workbook contains no usable maturities inside this
    # horizon, not necessarily that the workbook itself is empty.
    latest_date = pd.to_datetime(latest_date)
    max_maturity_date = latest_date + pd.Timedelta(days=max_years * 365)
    df_grouping_graph = df_grouping.copy()
    df_grouping_graph["maturity_date2"] = pd.to_datetime(df_grouping_graph["maturity_date2"])
    df_grouping_graph = df_grouping_graph[
        (df_grouping_graph["maturity_date2"] > latest_date)
        & (df_grouping_graph["maturity_date2"] <= max_maturity_date)
    ].copy()
    if df_grouping_graph.empty:
        raise ValueError(f"No cleaned observations are available for the {curve_name} curve.")
    df_grouping_graph["days_passed"] = (
        latest_date - pd.to_datetime(df_grouping_graph["trade_date"])
    ) // np.timedelta64(1, "D")

    df_aged = df_grouping_graph.groupby("maturity_date2")[
        ["weighted_rate", "days_passed", "notional"]
    ].apply(lambda g: YC_P.age_weighting(g, a=a))
    # df_aged contains one yield per maturity date after combining duplicate
    # trades. Newer trades and trades with greater quantity have more influence.
    # Failures here usually indicate missing quantities, zero quantities, or
    # invalid numeric values in the source workbook.
    df_aged = df_aged[(df_aged.index - latest_date).days > 1]
    if df_aged.empty:
        raise ValueError("No maturity points remain for NSS calibration.")
    if len(df_aged) < 3:
        raise ValueError("At least three maturity points are required for NSS calibration.")

    years = pd.Series(
        df_aged.values,
        np.round(
            ((df_aged.index - latest_date) / np.timedelta64(365, "D")), 3
        ),
    )
    return df_grouping_graph, df_aged, years


def calibrate_nss_curve(years):
    pc_curve = Curve(years.index.values, years.values)
    nss = YC_P.NSS_variables()
    NelsonSiegelAugmented.calibrate = YC_P.calibrate_safe
    # Calibration adjusts the six NSS parameters until the model is as close
    # as possible to the observed yields. calibrate_safe returns the optimizer
    # result, including success/failure information used by the statistics.
    optimization_result = nss.calibrate(pc_curve)
    nss_stats = YC_P.nss_fit_statistics(nss, pc_curve, optimization_result)
    return pc_curve, nss, optimization_result, nss_stats


@st.cache_data(show_spinner=False)
def parameter_a_rmse_sweep(
    df_grouping,
    df_LR_POST,
    latest_date,
    max_years,
    curve_name,
    min_a,
    max_a,
    n_points,
):
    latest_date = pd.to_datetime(latest_date)
    max_maturity_date = latest_date + pd.Timedelta(days=max_years * 365)
    raw_maturities = pd.to_datetime(df_LR_POST["maturity_date2"])
    raw_mask = (raw_maturities > latest_date) & (
        raw_maturities <= max_maturity_date
    )
    raw_times = (
        (raw_maturities[raw_mask] - latest_date) / pd.Timedelta(days=365)
    ).to_numpy(dtype=float)
    raw_rates = pd.to_numeric(
        df_LR_POST.loc[raw_mask, "rate"], errors="coerce"
    ).to_numpy(dtype=float)

    a_values = np.linspace(float(min_a), float(max_a), int(n_points))
    rows = []
    for a in a_values:
        try:
            _, _, years = prepare_curve_points(
                df_grouping, latest_date, max_years, curve_name, a=float(a)
            )
            _, _, _, stats = calibrate_nss_curve(years)
            rmse = stats["RMSE"]
            optimization_successful = stats["Optimization successful"]
        except Exception:
            rmse = np.nan
            optimization_successful = False
        rows.append(
            {
                "a": float(a),
                "RMSE": rmse,
                "Optimization successful": optimization_successful,
            }
        )
    return pd.DataFrame(rows)


def validation_dashboard(df_grouping, df_LR_POST, latest_date, max_years, curve_name):
    st.subheader("Age-weight parameter a validation")
    min_col, max_col, points_col = st.columns(3)
    min_a = min_col.number_input(
        "Minimum a", value=-0.5, step=0.025, format="%.3f"
    )
    max_a = max_col.number_input(
        "Maximum a", value=3.0, step=0.025, format="%.3f"
    )
    n_points = points_col.number_input(
        "Number of points", value=30, min_value=2, step=1
    )
    if min_a >= max_a:
        st.warning("Minimum a must be less than maximum a.")
    else:
        st.write(
            f"NSS calibration RMSE for {int(n_points)} values of a "
            f"from {min_a:g} to {max_a:g}."
        )
        if st.checkbox(f"Run RMSE sweep ({int(n_points)} NSS fits)"):
            with st.spinner("Fitting NSS curve for each a value..."):
                sweep_df = parameter_a_rmse_sweep(
                    df_grouping,
                    df_LR_POST,
                    latest_date,
                    max_years,
                    curve_name,
                    float(min_a),
                    float(max_a),
                    int(n_points),
                )
            st.plotly_chart(
                YC_G.parameter_a_error_plotly(sweep_df),
                use_container_width=True,
            )
            st.dataframe(sweep_df, use_container_width=True)

    st.divider()
    st.subheader("Same-maturity yield trend")
    maturity_counts = (
        pd.to_datetime(df_LR_POST["maturity_date2"])
        .dropna()
        .value_counts()
        .sort_index()
    )
    if maturity_counts.empty:
        st.info("No maturity dates available.")
        return
    def maturity_label(value):
        count = int(maturity_counts[value])
        unit = "point" if count == 1 else "points"
        return f"{pd.Timestamp(value):%Y-%m-%d} — {count} {unit}"

    selected_maturity = st.selectbox(
        "Maturity date",
        maturity_counts.index,
        format_func=maturity_label,
    )
    selected_maturity = pd.Timestamp(selected_maturity)
    maturity_data = df_LR_POST[
        pd.to_datetime(df_LR_POST["maturity_date2"]) == selected_maturity
    ].copy()
    maturity_data["trade_date"] = pd.to_datetime(maturity_data["trade_date"])
    maturity_data["days_passed"] = (
        pd.to_datetime(latest_date) - maturity_data["trade_date"]
    ).dt.days
    maturity_data = maturity_data.sort_values("trade_date")
    st.caption(
        f"{len(maturity_data)} trades across "
        f"{maturity_data['trade_date'].nunique()} trade dates"
    )
    st.plotly_chart(
        YC_G.maturity_trend_plotly(maturity_data, selected_maturity),
        use_container_width=True,
    )


def build_nss_curve(df_grouping, latest_date, max_years, curve_name, a=0.2):
    # Plain-language workflow:
    # 1. Keep only trades inside this curve's maturity range.
    # 2. Combine trades with the same maturity into weighted yields.
    # 3. Give newer trades more influence than older trades.
    # 4. Convert maturity dates into year values used by the NSS model.
    # 5. Fit the Nelson-Siegel-Svensson curve to those observed points.
    # 6. Generate smooth rates for the final interactive chart.
    df_grouping_graph, df_aged, years = prepare_curve_points(
        df_grouping, latest_date, max_years, curve_name, a=a
    )
    pc_curve, nss, optimization_result, nss_stats = calibrate_nss_curve(years)

    with st.expander(f"{curve_name} curve diagnostics", expanded=False):
        grouped_data_display = df_grouping_graph.rename(
            columns={"maturity_date2": "years_to_maturity"}
        )
        st.write("Grouped and age-weighting input data")
        st.dataframe(grouped_data_display, use_container_width=True)
        processing_data(df_aged, years)

        #### NSS Curve
        st.plotly_chart(
            YC_G.plot_curve_plotly(pc_curve, f"{curve_name} Curve Before NSS Calibration"),
            use_container_width=True,
        )

        st.write(f"{curve_name} NSS calibrated model")
        st.plotly_chart(
            YC_G.plot_model_params_plotly(nss, pc_curve, min(max_years, 10)),
            use_container_width=True,
        )

    st.subheader(f"{curve_name} NSS optimization statistics")
    # These statistics compare the calibrated model with the observed points
    # actually used for this curve. They do not describe the original worksheet
    # or rows removed as invalid data or regression outliers.
    st.dataframe(
        pd.DataFrame(
            {"Value": nss_stats.values()},
            index=nss_stats.keys(),
        ),
        use_container_width=True,
    )

    new_times = YC_G.new_times(max_years)
    new_rates = nss.d_rate(new_times)

    result_df = pd.DataFrame({
        "Time(Years)": new_times,
        "Rate": new_rates
    })

    result_df["Rate"] = result_df["Rate"].astype(np.float64)

    calibration_times = np.asarray(years.index.values, dtype=np.float64)
    calibration_rates = np.asarray(years.values, dtype=np.float64)
    model_rates = np.asarray(nss.d_rate(calibration_times), dtype=np.float64)
    calibration_comparison_df = pd.DataFrame(
        {
            "years_to_maturity": calibration_times,
            "Observed Yield (%)": calibration_rates,
            "NSS Model Yield (%)": model_rates,
        }
    )
    requested_times = np.array([0.083, 0.167, 0.25, 0.75], dtype=np.float64)
    requested_points_df = pd.DataFrame(
        {
            "Time(Years)": requested_times,
            "Rate": np.asarray(nss.d_rate(requested_times), dtype=np.float64),
        }
    )
    return result_df, calibration_comparison_df, requested_points_df
