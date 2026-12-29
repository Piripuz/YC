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

# Internal Libraries 
import YC_Parameters as YC_P
import YC_Graphs as YC_G
import YC_dataVisual as YC_dV

# Web App tool
import streamlit as st                                                                  #FIXME: Will Require Modification, since Streamlit specific
import openpyxl as op
import xlsxwriter
from io import BytesIO

st.set_page_config(
    page_title="Yield Curve Analysis",
    layout="wide",
)


# -----------------------------------------------------------------------------
# MAIN CODE
### Upload File
@st.cache_data
def load_data(uploaded_file):
    # This function opens the Excel workbook selected in the upload control.
    # If no file has been selected, there is nothing for pandas to read.
    # Troubleshooting: select an .xlsx file before investigating later errors.
    if uploaded_file is None:
        raise RuntimeError("No XLSX was uploaded.")
    return pd.read_excel(uploaded_file)


def main():
    uploaded_file = st.file_uploader("Upload your XLSX file", type=["xlsx"])
    if uploaded_file is None:
        st.info("Please upload an XLSX file.")
        st.stop()

    try:
        # -----------------------------------------------------------------------------
        # INPUT
        ### READ IN FILE
        raw_data = load_data(uploaded_file)
        # raw_data is the worksheet exactly as it was read from Excel.
        # It has not yet been cleaned or filtered. If the application reports
        # missing columns, unexpected dates, or unexpected values, inspect this
        # dataframe first. The worksheet must contain rate, maturity date,
        # trade date, settlement date, and quantity columns.
        input_data_expander = st.expander(
            "Input and regression preparation data",
            expanded=False,
        )
        input_data_expander.write("Raw data, straight from excel")
        input_data_expander.dataframe(raw_data)
        ###(Data_Test)Basic Raw Data Insights, used with Streamlit
        # YC_dV.raw_data_exploration(raw_data)

        ### Normalize column names before using them
        raw_data = raw_data.copy()
        raw_data.columns = [x.strip().lower().replace(" ", "_") for x in raw_data.columns]

        required_columns = [
            "rate",
            "maturity_date",
            "trade_date",
            "settlement_date",
            "quantity",
        ]
        if not set(required_columns).issubset(raw_data.columns):
            raise OSError(
                f"Missing required columns.\n"
                f"Expected: {required_columns}\n"
                f"Found: {list(raw_data.columns)}"
            )
        raw_data = raw_data[required_columns].copy()

        # Dates are converted into real calendar dates so the application can
        # compare trades with their maturity dates. Rows with unreadable dates
        # are discarded because they cannot be used in a time-based curve.
        raw_data["trade_date"] = pd.to_datetime(raw_data["trade_date"], errors="coerce")
        raw_data["maturity_date"] = pd.to_datetime(raw_data["maturity_date"], errors="coerce")
        raw_data["settlement_date"] = pd.to_datetime(raw_data["settlement_date"], errors="coerce")
        raw_data = raw_data.dropna(subset=["trade_date", "maturity_date", "settlement_date"]).copy()

        last_day_filter = raw_data["trade_date"].max() + pd.Timedelta(days=1)
        raw_data = raw_data[raw_data["maturity_date"] > last_day_filter].copy()
        raw_data["trade_date"] = raw_data["trade_date"].dt.normalize()
        raw_data = raw_data.sort_values("trade_date")
        raw_data["group"] = ((raw_data["trade_date"].max() - raw_data["trade_date"]).dt.days // YC_P.days_input())
        raw_data = raw_data[raw_data["group"] == 0].copy()

        max_days = YC_P.long_curve_days_input()
        days_to_maturity = (raw_data["maturity_date"] - raw_data["trade_date"]).dt.days
        raw_data = raw_data[(days_to_maturity >= 0) & (days_to_maturity <= max_days)].copy()
        # This keeps instruments that mature after the trade date and within the
        # broad source-data window. If this is empty, check the Excel date format,
        # whether maturity dates are in the future, and the configured range in
        # YC_Parameters.py.
        if raw_data.empty:
            raise ValueError("No rows remain after date and maturity filtering.")

        input_data_expander.write("Filtered data, Maturity Date > Trade Date Max")
        input_data_expander.dataframe(raw_data)

        # -----------------------------------------------------------------------------
        # DATA FORMATTING
        ### Making data uniform
        df_org = raw_data.copy()

        ### Formatting from obj to str
        for col in ["rate", "quantity"]:
            df_org[col] = pd.to_numeric(df_org[col].astype(str).str.strip(), errors="coerce")

        df_org = df_org.dropna(subset=["rate", "quantity"]).copy()

        ### Remove all rows where rate value is 0
        df_org = df_org[df_org["rate"] != 0].copy()
        # Rates and quantities are converted from Excel text into numbers.
        # Blank, non-numeric, and zero-rate rows are removed before calculations.
        # A rate is the observed yield; quantity is used to decide how much
        # influence each trade has on a weighted average.
        if df_org.empty:
            raise ValueError("No valid rows remain after numeric and rate filtering.")

        ### Adding column
        df_org["notional"] = df_org["quantity"]

        ### Convert values to datetime object, round datetime property of timestamp to beginning of day
        for column in ["maturity_date", "trade_date", "settlement_date"]:
            try:
                df_org[column] = pd.to_datetime(df_org[column], errors="coerce").dt.floor("D")
            except (TypeError, ValueError):
                raise ValueError(f"Column {column} not properly formatted as a date")

        df_org = df_org.dropna(subset=["maturity_date", "trade_date", "settlement_date"]).copy()

        ###(Data_Test)Basic Data Insights, used with Streamlit
        # YC_dV.data_exploration(df_org)

        # -----------------------------------------------------------------------------
        # Logarithmic Regression Analysis
        ### Preparing data frame for Regression model
        df_calc_1 = df_org[["rate", "maturity_date", "trade_date", "notional"]].copy()
        df_calc_1["maturity_date2"] = df_calc_1["maturity_date"].copy()
        calc_day = df_calc_1["trade_date"].max() + pd.Timedelta(days=1)
        df_calc_1["maturity_date"] = np.round(
            (df_calc_1["maturity_date"] - calc_day) / np.timedelta64(365, "D"),
            4,
        )
        df_calc_1 = df_calc_1[df_calc_1["maturity_date"] > 0].copy()
        df_calc_1["logs"] = np.log(df_calc_1["maturity_date"])
        df_calc_1["actual"] = df_calc_1["rate"]
        df_calc_1 = df_calc_1.dropna().copy()
        df_calc_1 = df_calc_1.sort_values(by="maturity_date", ascending=True)
        df_calc_1.reset_index(drop=True, inplace=True)
        # df_calc_1 is the cleaned input used by the first statistical model.
        # Each maturity date has been converted from a calendar date into a
        # number of years. The logarithm is used because yield changes often
        # behave differently at short and long maturities. A maturity of zero
        # or less cannot be logged, so those rows are removed.
        input_data_expander.write("Prepped data frame for Regression model")
        prepared_data_display = df_calc_1.rename(
            columns={"maturity_date2": "years_to_maturity"}
        )
        input_data_expander.dataframe(prepared_data_display)

        if df_calc_1.empty:
            raise ValueError("No valid rows after filtering.")
        if len(df_calc_1) < 3:
            raise ValueError("At least three valid observations are required for regression.")
        if df_calc_1["logs"].nunique() < 2:
            raise ValueError("Not enough variation in maturity dates to fit the regression.")
        if not np.isfinite(df_calc_1["rate"]).all():
            raise ValueError("Non-finite rates remain in the dataset.")

        ### Preparing Regression model
        y = df_calc_1["rate"]
        X = df_calc_1["logs"]
        X = sm.add_constant(X)  # Include intercept
        model = sm.OLS(y, X).fit()
        SEY = np.sqrt(model.mse_resid) * 2
        intercept = model.params["const"]
        slope = model.params["logs"]

        ### Preparing data frame with Regression model Data
        ### Logarithmic Regression Graph w/outliers
        df_LR_FILTER = df_calc_1.copy()
        df_LR_FILTER["estimated"] = intercept + slope * df_LR_FILTER["logs"]
        df_LR_FILTER["residual"] = (df_LR_FILTER["actual"] - df_LR_FILTER["estimated"]).abs()
        df_LR_FILTER["std_pos"] = df_LR_FILTER["estimated"] + SEY
        df_LR_FILTER["std_neg"] = df_LR_FILTER["estimated"] - SEY

        ### Logarithmic Regression Graph w/ NO-outliers
        df_LR_POST = df_LR_FILTER[
            (df_LR_FILTER["rate"] > df_LR_FILTER["std_neg"]) & (df_LR_FILTER["rate"] < df_LR_FILTER["std_pos"])
        ].copy()
        df_LR_POST.reset_index(drop=True, inplace=True)
        # The regression estimates a typical yield for each maturity. Rows that
        # fall outside the estimated yield plus or minus the error band are
        # treated as possible outliers and are excluded from curve construction.
        # If every row is removed, check for unusual rates, inconsistent units,
        # or too little data.
        if df_LR_POST.empty:
            raise ValueError("The regression filter removed every observation.")

        ###(Data_Test)Logarithmic Regression Analysis, used with Streamlit
        YC_dV.log_regr_analysis(df_calc_1, model, df_LR_FILTER, df_LR_POST)

        # -----------------------------------------------------------------------------
        # Data Analysis
        with st.expander("Post-filtered regression data analysis", expanded=False):
            st.write("Data Post-filtered with Logarithmic Regression Model Stats")
            st.write(df_LR_POST.describe())

            distribution_columns = [
                "rate",
                "maturity_date",
                "notional",
                "logs",
                "actual",
                "estimated",
                "residual",
                "std_pos",
                "std_neg",
            ]
            for column in distribution_columns:
                if column not in df_LR_POST.columns:
                    continue
                fig_stats2 = px.histogram(
                    df_LR_POST,
                    x=column,
                    title=f"{column} Distribution",
                    marginal="box",
                )
                fig_stats2.update_layout(height=500)
                st.plotly_chart(fig_stats2, use_container_width=True)

            YC_dV.data_analysis(df_LR_POST)

        # -----------------------------------------------------------------------------
        # PROCESSING DATA
        ### Group represents all trades with the same maturity on the same day.
        ### The group returns a weighted_rate and summed notional.
        df_grouping = (
            df_LR_POST.groupby(["trade_date", "maturity_date2"], as_index=False)
            .apply(
                YC_P.aggregate_group,
                include_groups=False,
            )
            .reset_index(drop=True)
        )

        # SINGLE YIELD CURVES
        latest_date_file = df_org["trade_date"].max()
        latest_date = latest_date_file - YC_P.trade_date_input() * Day()

        # -----------------------------------------------------------------------------
        # SINGLE YIELD CURVES
        curve_name = "15-Year"
        max_years = 15
        result_df, calibration_comparison_df, requested_points_df = (
            YC_dV.nss_smallBoy_with_requested_points(
                df_grouping.copy(),
                latest_date,
                max_years,
                curve_name,
            )
        )

        one_year_left, fifteen_year_right = st.columns(2)
        with one_year_left:
            #st.subheader("1-Year Yield Curve")
            one_year_figure = YC_G.NSS_results_plotly(
                result_df,
                "1-Year",
                max_years=1,
                months_axis=True,
                highlighted_points=requested_points_df,
            )
            st.plotly_chart(one_year_figure, use_container_width=True)
        with fifteen_year_right:
            #st.subheader(f"{curve_name} Yield Curve")
            curve_figure = YC_G.NSS_results_plotly(
                result_df,
                curve_name,
                highlighted_points=requested_points_df,
            )
            st.plotly_chart(curve_figure, use_container_width=True)

        # -----------------------------------------------------------------------------

        # XLSX file
        ### Output FILE
        def to_excel(df_self, sheet_name="Sheet1"):
            output = BytesIO()
            with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
                df_self.to_excel(writer, sheet_name=sheet_name, index=False)
            return output.getvalue()

        st.subheader("NSS input-output")
        st.download_button(
            label="Download as XLSX Excel",
            data=to_excel(calibration_comparison_df, "NSS input-output"),
            file_name="NSS input-output.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

        # Create download button
        st.subheader("NSS benchmark curve")
        benchmark_export_df = (
            pd.concat([result_df, requested_points_df], ignore_index=True)
            .drop_duplicates(subset=["Time(Years)"], keep="last")
            .sort_values("Time(Years)")
            .assign(Curve=curve_name)
        )
        st.download_button(
            label="Download as XLSX Excel",
            data=to_excel(benchmark_export_df),
            file_name="NSS benchmark curve.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    except FileNotFoundError:
        st.error("The uploaded file could not be found.")
    except OSError as e:
        st.error(f"Data file error: {e}")
    except ValueError as e:
        st.error(f"Data validation error: {e}")
    except Exception as e:
        st.exception(e)


if __name__ == "__main__":
    main()
