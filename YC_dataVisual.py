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
import matplotlib.pyplot as plt

# Internal Libraries 
import YC_Parameters as YC_P
import YC_Graphs as YC_G

# Web App tool
import streamlit as st                                                                  
import openpyxl as op
import xlsxwriter
from io import BytesIO

#-------------------------------------------------------------------------------------
#All of the following code is for data visualization/troubleshooting
#Used with Streamlit Front-End
#Modify code to work with local enviornment
#-------------------------------------------------------------------------------------

def raw_data_exploration(self):
    ### Raw Data Exploration
    # Verify data is being input to the program 
    st.write("Inputs from Data Set")
    st.write(self)
    return

def data_exploration(self):
    ### Data Exploration
    # Basic Data Insights 
    st.write('FIXME')
    st.write("Quick Raw Data Stats")
    st.write(self.describe())
    return

def log_regr_analysis(df_calc_1,model,df_LR_FILTER,df_LR_POST):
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
    fig1 = YC_G.regression_curve(df_LR_FILTER)
    st.plotly_chart(
        YC_G.regression_curve_plotly(df_LR_FILTER),
        use_container_width=True,
    )
    
    ### Logarithmic Regression Graph w/ NO-outliers
    fig2 = YC_G.new_regression_curve(df_LR_FILTER, df_LR_POST)
    st.plotly_chart(
        YC_G.new_regression_curve_plotly(df_LR_FILTER, df_LR_POST),
        use_container_width=True,
    )
    return

def data_analysis(df_LR_POST):
    # Notes:
    # Values near +1 move together, values near -1 move in opposite directions,
    # and values near 0 have little linear relationship. Correlation does not
    # prove that one field causes another; it is a troubleshooting aid.
    ### Corralations
    st.write("Data Correlations")
    corr_plot_data = df_LR_POST.select_dtypes(exclude="object").corr()
    st.write(corr_plot_data)
    fig_stats = px.imshow(corr_plot_data, text_auto=True, color_continuous_scale='RdBu', zmin=-1, zmax=1)
    fig_stats.update_layout(height=650)
    st.plotly_chart(fig_stats, use_container_width=True)
    return

def processing_data(latest_date_file, latest_date, df_aged, years, curve_name):
    maturity_label = "years_to_maturity"
    ### Max Trade Date + 1 
    #st.write("Max Trade Date in Data Set")
    #st.write(f"The latest date in the Excel file is: {latest_date_file}")
    #st.write(f"Trade Date used:      {latest_date}")
    
    ### Calculating Age and Market Value weighted yield, using age factor(decay)
    st.write("After Age_weighting")
    st.dataframe(df_aged.rename_axis(maturity_label), use_container_width=True)
    
    ### Filtering rows based on how old the index dates are, keep dates more than 1 day in the future
    st.write("Dates more than 1 day in the future")
    st.dataframe(df_aged.rename_axis(maturity_label), use_container_width=True)
    
    ### Converting dates on the index into time in years(rounded to 3 decimal places), then using results as an index
    st.write(f"{maturity_label.replace('_', ' ').title()}/Yields(%)")
    st.dataframe(years.rename_axis(maturity_label), use_container_width=True)
    st.write("Yields(%) stats")
    st.dataframe(years.describe(), use_container_width=True)   
         
    ### Maturity/Yield observations prior to NSS calibration
    #st.write(f"{maturity_label.replace('_', ' ').title()}/Yields(%)")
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
    return

def nss_smallBoy_with_requested_points(df_grouping, latest_date, max_years, curve_name):
    # Plain-language workflow:
    # 1. Keep only trades inside this curve's maturity range.
    # 2. Combine trades with the same maturity into weighted yields.
    # 3. Give newer trades more influence than older trades.
    # 4. Convert maturity dates into year values used by the NSS model.
    # 5. Fit the Nelson-Siegel-Svensson curve to those observed points.
    # 6. Generate smooth rates for the final interactive chart.
    ### Find Timedelta, then divide by a day(converts each duration into whole days)
    df_grouping_graph = df_grouping.copy()
    # This is the curve-specific slice of the shared cleaned data. An empty
    # slice means the workbook contains no usable maturities inside this
    # horizon, not necessarily that the workbook itself is empty.
    max_maturity_date = pd.to_datetime(latest_date) + pd.Timedelta(days=max_years * 365)
    df_grouping_graph["maturity_date2"] = pd.to_datetime(df_grouping_graph["maturity_date2"])
    df_grouping_graph = df_grouping_graph[
        (df_grouping_graph["maturity_date2"] > pd.to_datetime(latest_date))
        & (df_grouping_graph["maturity_date2"] <= max_maturity_date)
    ].copy()
    if df_grouping_graph.empty:
        raise ValueError(f"No cleaned observations are available for the {curve_name} curve.")
    df_grouping_graph["days_passed"] = (
        pd.to_datetime(latest_date) - pd.to_datetime(df_grouping_graph["trade_date"])
    ) // np.timedelta64(1, "D")

    ### Calculating Age and Market Value weighted yield, using age factor(decay)
    df_aged = df_grouping_graph.groupby("maturity_date2")[
        ["weighted_rate", "days_passed", "notional"]
    ].apply(YC_P.age_weighting)
    # df_aged contains one yield per maturity date after combining duplicate
    # trades. Newer trades and trades with greater quantity have more influence.
    # Failures here usually indicate missing quantities, zero quantities, or
    # invalid numeric values in the source workbook.

    ### Filtering rows based on how old the index dates are, keep dates more than 1 day in the future
    df_aged = df_aged[(df_aged.index - pd.to_datetime(latest_date)).days > 1]
    if df_aged.empty:
        raise ValueError("No maturity points remain for NSS calibration.")
    if len(df_aged) < 3:
        raise ValueError("At least three maturity points are required for NSS calibration.")

    ### Converting dates on the index into time in years(rounded to 3 decimal places), then using results as an index
    years = pd.Series(
        df_aged.values,
        np.round(
            ((df_aged.index - pd.to_datetime(latest_date)) / np.timedelta64(365, "D")), 3
        ),
    )
    
    with st.expander(f"{curve_name} curve diagnostics", expanded=False):
        ###(Data_Test)Results from processing data
        grouped_data_display = df_grouping_graph.rename(
            columns={"maturity_date2": "years_to_maturity"}
        )
        st.write("Grouped and age-weighting input data")
        st.dataframe(grouped_data_display, use_container_width=True)
        processing_data(df_grouping_graph, latest_date, df_aged, years, curve_name)

        #### NSS Curve
        pc_curve = Curve(years.index.values, years.values)
        #st.write(f"{curve_name} curve before NSS calibration")
        st.plotly_chart(
            YC_G.plot_curve_plotly(pc_curve, f"{curve_name} Curve Before NSS Calibration"),
            use_container_width=True,
        )

        nss = YC_P.NSS_variables()
        NelsonSiegelAugmented.calibrate = YC_P.calibrate_safe
        # Calibration adjusts the six NSS parameters until the model is as close
        # as possible to the observed yields. calibrate_safe returns the optimizer
        # result, including success/failure information used below.
        optimization_result = nss.calibrate(pc_curve)
        nss_stats = YC_P.nss_fit_statistics(
            nss,
            pc_curve,
            optimization_result,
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
    #return
    
