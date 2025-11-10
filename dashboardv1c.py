# ============================================================
# CUSTOMER SPENDING DASHBOARD (SUPER-COMMENTED)
# ============================================================
# GOAL:
# Build a small website (using Streamlit) that reads an Excel file,
# lets you filter the data, and shows charts + simple ML models.

# -------------------------
# 0) IMPORT THE LIBRARIES
# -------------------------
# "import" means bring the tool into our script so we can use it.

import streamlit as st          # Streamlit = make web apps with Python, very easily
import pandas as pd             # Pandas = work with tables (DataFrames)
import numpy as np              # NumPy = math helpers (arrays, infinity, etc.)
import matplotlib.pyplot as plt # Matplotlib = plotting library
import seaborn as sns           # Seaborn = prettier charts on top of Matplotlib

# -------------------------------
# 1) BASIC PAGE CONFIGURATION
# -------------------------------
# This sets how the Streamlit page looks (title, icon, layout).
st.set_page_config(
    page_title="Customer Spending Dashboard",  # text in the browser tab
    page_icon="💰",                             # small emoji icon in the tab
    layout="wide"                               # use the full width of the page
)
sns.set(style="whitegrid")  # give charts a clean white background with gridlines

# ----------------------------------------------------------
# 2) LOAD THE DATA FROM EXCEL (WITH CACHING TO SPEED IT UP)
# ----------------------------------------------------------
# We put our loading code inside a function so Streamlit can "cache" it.
# Caching = remember the result, so if you re-run, it won't re-read the file each time.
@st.cache_data
def load_data(path="merged_cleaned.xlsx"):
    # Read the Excel file into a DataFrame (table in memory).
    # Needs 'openpyxl' library for .xlsx files.
    df = pd.read_excel(path)

    # Some columns in spreadsheets look like dates, but are actually text.
    # We convert them into real "datetime" type so we can use .dt.year, etc.
    for c in ["order_date", "shipping_date"]:
        if c in df.columns:  # make sure the column exists to avoid errors
            # errors="coerce" turns bad/invalid values into NaT (Not-a-Time)
            df[c] = pd.to_datetime(df[c], errors="coerce")

    # Many charts need year/month. If your file doesn’t have them,
    # we create them from the order_date / shipping_date.
    if "order_year" not in df.columns and "order_date" in df.columns:
        df["order_year"] = df["order_date"].dt.year
    if "order_month" not in df.columns and "order_date" in df.columns:
        df["order_month"] = df["order_date"].dt.month
    if "ship_year" not in df.columns and "shipping_date" in df.columns:
        df["ship_year"] = df["shipping_date"].dt.year
    if "ship_month" not in df.columns and "shipping_date" in df.columns:
        df["ship_month"] = df["shipping_date"].dt.month

    # Optional: group numeric age into friendly buckets (18–25, 26–35, etc.)
    # This makes charts easier to read than raw ages.
    if "age_group" not in df.columns and "age" in df.columns:
        df["age_group"] = pd.cut(
            df["age"],                                # which numbers to bucket
            bins=[18, 25, 35, 45, 55, 65, 200],       # bucket edges
            labels=["18–25", "26–35", "36–45", "46–55", "56–65", "66+"],
            right=False                                # include the left edge (e.g., 18)
        )

    # Always return the DataFrame at the end of the function.
    return df

# Actually load the file. The first run reads it; later runs use the cache.
df = load_data("merged_cleaned.xlsx")

# ---------------------------------------------------
# 3) SIDEBAR FILTERS (THE LITTLE PANEL ON THE LEFT)
# ---------------------------------------------------
# We create dropdowns/multi-selects. Picking values narrows the data.
st.sidebar.header("🔎 Filters")  # a small title in the sidebar

# We build lists of available options for each filter.
# If a column is missing in your file, we use an empty list to avoid crashing.
years      = sorted(df["order_year"].dropna().unique().tolist()) if "order_year"   in df else []
months     = list(range(1, 13))  # 1..12
countries  = sorted(df["country"].dropna().unique().tolist())    if "country"      in df else []
genders    = sorted(df["gender"].dropna().unique().tolist())     if "gender"       in df else []
age_groups = df["age_group"].dropna().unique().tolist()          if "age_group"    in df else []
customers   = sorted(df["name"].dropna().unique().tolist()) if "name" in df else []
product_cat   = sorted(df["product_category"].dropna().unique().tolist()) if "product_category" in df else []
products   = sorted(df["product_name"].dropna().unique().tolist()) if "product_name" in df else []

# Draw the actual filter widgets that users click on.
# "default=..." means what is selected when the app loads.
f_year    = st.sidebar.multiselect("Order Year",  years,   default=years)
f_month   = st.sidebar.multiselect("Order Month", months,  default=months)
f_country = st.sidebar.multiselect(
    "Country",
    countries,
    default=countries[:10] if len(countries) > 10 else countries  # don't auto-select hundreds
)
f_gender  = st.sidebar.multiselect("Gender",     genders,    default=genders)
f_age     = st.sidebar.multiselect("Age Group",  age_groups, default=age_groups)
f_customer = st.sidebar.multiselect("Customer",    customers,   default=[])
f_productcat = st.sidebar.multiselect("Product Category",    product_cat,   default=[])
f_product = st.sidebar.multiselect("Product",    products,   default=[])

# Create a True/False mask the same length as the table.
# Start with all True (keep all rows), then turn some False if they don't pass a filter.
mask = pd.Series(True, index=df.index)

# For each filter: if the column exists AND the user picked something,
# keep only rows whose values are in the chosen list.
if "order_year"   in df and f_year:     mask &= df["order_year"].isin(f_year)
if "order_month"  in df and f_month:    mask &= df["order_month"].isin(f_month)
if "country"      in df and f_country:  mask &= df["country"].isin(f_country)
if "gender"       in df and f_gender:   mask &= df["gender"].isin(f_gender)
if "age_group"    in df and f_age:      mask &= df["age_group"].isin(f_age)
if "name" in df and f_customer:  mask &= df["name"].isin(f_customer)
if "product_category" in df and f_productcat:  mask &= df["product_category"].isin(f_productcat)
if "product_name" in df and f_product:  mask &= df["product_name"].isin(f_product)

# Apply the mask to get the filtered DataFrame (only rows that passed all filters).
dff = df[mask].copy()  # .copy() avoids warning messages later

# -----------------------------------
# 4) HEADER + KPI (SMALL NUMBER CARDS)
# -----------------------------------
# Title at the top of the page.
st.title("💰 Customer Spending Dashboard")
# Small grey subtitle line for context.
st.caption("Interactive analysis of demographics, purchasing behavior, and logistics.")

# Make 4 equal-width columns to place our KPI boxes next to each other.
col1, col2, col3, col4 = st.columns(4)

# KPI 1: Total Revenue — sum of 'total_after_tax'
with col1:
    # if the column doesn't exist, use 0.0 to avoid crashing
    revenue = float(dff["total_after_tax"].sum()) if "total_after_tax" in dff else 0.0
    # st.metric draws a nice big number with a label
    st.metric("Total Revenue", f"${revenue:,.0f}")

# KPI 2: Average Order Value — mean of 'total_after_tax'
with col2:
    aov = float(dff["total_after_tax"].mean()) if "total_after_tax" in dff else 0.0
    st.metric("Avg Order Value", f"${aov:,.2f}")

# KPI 3: Orders — count of unique 'order_id' (fallback to row count)
with col3:
    orders = dff["order_id"].nunique() if "order_id" in dff else len(dff)
    st.metric("Orders", f"{orders:,}")

# KPI 4: Customers — count of unique 'customer_id'
with col4:
    customers = dff["customer_id"].nunique() if "customer_id" in dff else 0
    st.metric("Customers", f"{customers:,}")

# Draw a horizontal divider line for cleanliness.
st.divider()

# -----------------------------------------
# 5) TABS (LIKE PAGES INSIDE THE SAME APP)
# -----------------------------------------
# We group content into tabs so the page isn’t too long.
tab_overview, tab_demo, tab_customers, tab_products, tab_category, tab_logistics, tab_model, tab_export = st.tabs(
    ["📈 Overview", "🧑‍🤝‍🧑 Demographics", "🏆 Customers", "🛒 Products", "📊 Category Insights", "🚚 Logistics", "🤖 Future Projection", "⬇️ Export"]
)



# ============================
# TAB A: OVERVIEW
# ============================
with tab_overview:
    # Split this tab into two columns (left/right)
    left, right = st.columns((1, 1))

    # ----- LEFT: Revenue Trend over time (Line Chart) -----
    with left:
        # We need these columns to build the chart.
        needed = {"order_year", "order_month", "total_after_tax"}
        if needed <= set(dff.columns):  # this checks "are all needed columns present?"
            # Group by year+month and sum revenue for each month
            trend = (
                dff.groupby(["order_year", "order_month"], observed=False)["total_after_tax"]
                .sum()
                .reset_index()
                .sort_values(["order_year", "order_month"])  # chronological order
            )
            # Create a real date for the first day of each month (YYYY-MM-01)
            trend["year_month"] = pd.to_datetime(
                trend["order_year"].astype(str) + "-" + trend["order_month"].astype(str) + "-01"
            )

            # Build the line chart with Matplotlib
            fig, ax = plt.subplots(figsize=(6, 3))  # width=6 inches, height=3 inches
            ax.plot(trend["year_month"], trend["total_after_tax"], marker="o")  # connect points with a line
            ax.set_title("Revenue Trend (by Month)")   # chart title
            ax.set_xlabel("Month")                     # x-axis label
            ax.set_ylabel("Total Revenue ($)")         # y-axis label
            fig.autofmt_xdate()                        # rotate date labels so they don't overlap
            st.pyplot(fig)                             # show the chart in Streamlit
        else:
            # If columns are missing, show a friendly note instead of crashing
            st.info("Revenue trend requires order_year, order_month, total_after_tax.")

    # ----- RIGHT: Countries by Average Spend (Bar Chart) -----
    with right:
        if {"country", "total_after_tax"} <= set(dff.columns):
            # Compute the mean spend per country, sort high to low, keep top 10
            top_c = (
                dff.groupby("country", observed=False)["total_after_tax"]
                .mean()
                .sort_values(ascending=False)
                .head(10)
                .reset_index()
            )
            # Create the bar chart
            fig, ax = plt.subplots(figsize=(6, 3))
            sns.barplot(x="country", y="total_after_tax", data=top_c, palette="mako", ax=ax)
            # Add nice $ labels on top of each bar
            for cont in ax.containers:
                ax.bar_label(cont, labels=[f"${v:,.0f}" for v in cont.datavalues],
                             label_type="edge", padding=2, fontsize=8)
            ax.set_title("Top 10 Countries by Avg Spending")
            ax.set_xlabel("Country")
            ax.set_ylabel("Avg Spend ($)")
            plt.xticks(rotation=45)  # rotate labels to avoid overlap
            st.pyplot(fig)
        else:
            st.info("Country view requires country and total_after_tax.")

# ============================
# TAB B: DEMOGRAPHICS
# ============================
with tab_demo:
    # Two charts side by side
    c1, c2 = st.columns((1, 1))

    # ----- LEFT: Avg spend by Age Group + Gender (Grouped Bars) -----
    with c1:
        if {"age_group", "gender", "total_after_tax"} <= set(dff.columns):
            fig, ax = plt.subplots(figsize=(6, 3))
            sns.barplot(
                data=dff,
                x="age_group",            # categories on x-axis
                y="total_after_tax",      # height of bars
                estimator="mean",         # use average for each bar
                errorbar=None,            # hide error bars for simplicity
                hue="gender",             # split each age group by gender
                palette="coolwarm",
                ax=ax
            )
            # Put $ amounts on bars
            for cont in ax.containers:
                ax.bar_label(cont, labels=[f"${v:,.0f}" for v in cont.datavalues],
                             label_type="edge", padding=2, fontsize=8)
            ax.set_title("Avg Spending by Age Group & Gender")
            ax.set_xlabel("Age Group")
            ax.set_ylabel("Avg Spend ($)")
            # Move legend outside so it doesn't cover the bars
            ax.legend(title="Gender", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
            st.pyplot(fig)
        else:
            st.info("Need age_group, gender, total_after_tax.")

    # ----- RIGHT: Income vs Spending (Scatter Plot) -----
    with c2:
        if {"income", "total_after_tax", "gender"} <= set(dff.columns):
            fig, ax = plt.subplots(figsize=(6, 3))
            sns.scatterplot(
                data=dff,
                x="income",               # horizontal position = income
                y="total_after_tax",      # vertical position = spending
                hue="gender",             # color points by gender
                alpha=0.4,                # transparency helps when points overlap
                palette="coolwarm",
                ax=ax
            )
            ax.set_title("Income vs Total Spending")
            ax.set_xlabel("Income ($)")
            ax.set_ylabel("Total Spending ($)")
            ax.legend(title="Gender", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
            st.pyplot(fig)
        else:
            st.info("Need income, total_after_tax, gender.")

    # A light divider line inside the tab
    st.markdown("---")

    # ----- BOTTOM: Top Countries split by Gender (Grouped Bars) -----
    if {"country", "gender", "total_after_tax"} <= set(dff.columns):
        # Step 1: find the top 10 countries by average spend overall
        top10_list = (
            dff.groupby("country", observed=False)["total_after_tax"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
            .index
        )
        # Step 2: keep rows only for those countries
        dft = dff[dff["country"].isin(top10_list)]
        # Step 3: plot grouped bars by gender within each country
        fig, ax = plt.subplots(figsize=(10, 3.5))
        sns.barplot(
            data=dft,
            x="country",
            y="total_after_tax",
            estimator="mean",
            errorbar=None,
            hue="gender",
            palette="coolwarm",
            ax=ax
        )
        for cont in ax.containers:
            ax.bar_label(cont, labels=[f"${v:,.0f}" for v in cont.datavalues],
                         label_type="edge", padding=2, fontsize=8)
        ax.set_title("Top Countries: Avg Spending by Gender")
        ax.set_xlabel("Country")
        ax.set_ylabel("Avg Spend ($)")
        ax.legend(title="Gender", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
        plt.xticks(rotation=45)
        st.pyplot(fig)

# ============================================================
# TAB C: CUSTOMERS (Top 10 contributors)
# ============================================================
with tab_customers:
    st.subheader("🏆 Top 10 Customers by Revenue")

    # -----------------------------
    # 1) Choose which name field to display
    # -----------------------------
    # Some datasets have "name" in the merged table; if not, we safely fall back to customer_id.
    display_name_col = "name" if "name" in dff.columns else "customer_id"

    # -----------------------------
    # 2) Aggregate revenue by customer
    # -----------------------------
    # We group by customer and sum 'total_after_tax' to get each customer's revenue.
    needed_cols = {"customer_id", "total_after_tax"}
    if not needed_cols.issubset(dff.columns):
        st.info("Customer view requires 'customer_id' and 'total_after_tax'.")
    else:
        # Build grouping keys (include 'name' if present so we can show it)
        group_keys = ["customer_id"]
        if display_name_col != "customer_id":
            group_keys.append(display_name_col)

        top_cust = (
            dff.groupby(group_keys, observed=False)["total_after_tax"]
               .sum()
               .reset_index()
               .sort_values("total_after_tax", ascending=False)
               .head(10)
        )

        # -----------------------------
        # 3) Compute KPIs for this tab
        # -----------------------------
        total_rev = float(dff["total_after_tax"].sum()) if "total_after_tax" in dff else 0.0
        top10_rev = float(top_cust["total_after_tax"].sum()) if not top_cust.empty else 0.0
        pct_of_total = (top10_rev / total_rev * 100.0) if total_rev > 0 else 0.0

        k1, k2 = st.columns(2)
        with k1:
            st.metric("Top 10 Combined Sales", f"${top10_rev:,.0f}")
        with k2:
            st.metric("% of Total Revenue", f"{pct_of_total:.1f}%")

        st.caption("These KPIs reflect the **filtered** data on the left (year, month, country, etc.).")

        # -----------------------------
        # 4) Add % of total and cumulative % per customer (Pareto-style)
        # -----------------------------
        if total_rev > 0:
            top_cust["pct_of_total"] = (top_cust["total_after_tax"] / total_rev * 100).round(2)
            top_cust["cumulative_pct"] = top_cust["pct_of_total"].cumsum().round(2)
        else:
            top_cust["pct_of_total"] = 0.0
            top_cust["cumulative_pct"] = 0.0

        # Rename columns nicely for display
        nice_name = "Customer Name" if display_name_col == "name" else "Customer"
        top_cust_display = top_cust.rename(columns={
            display_name_col: nice_name,
            "total_after_tax": "Revenue ($)",
            "pct_of_total": "% of Total",
            "cumulative_pct": "Cumulative %"
        })

        # -----------------------------
        # 5) Bar chart: Top 10 customers
        # -----------------------------
        # Horizontal bars make long names easier to read.
        import matplotlib.pyplot as plt
        import seaborn as sns
        sns.set(style="whitegrid")

        fig, ax = plt.subplots(figsize=(7, 3.8))
        sns.barplot(
            data=top_cust_display,
            x="Revenue ($)",
            y=nice_name,
            palette="crest"
        )

        # Add value labels on bars (formatted as dollars)
        for container in ax.containers:
            ax.bar_label(container, labels=[f"${v:,.0f}" for v in container.datavalues], padding=3, fontsize=8)

        ax.set_title("Top 10 Customers by Revenue")
        ax.set_xlabel("Revenue ($)")
        ax.set_ylabel(nice_name)
        st.pyplot(fig, use_container_width=True)

        # -----------------------------
        # 6) Data table preview + download
        # -----------------------------
        st.markdown("#### Details")
        st.dataframe(top_cust_display, use_container_width=True)

        # Allow download as CSV
        csv_bytes = top_cust_display.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Top 10 Customers (CSV)",
            data=csv_bytes,
            file_name="top_10_customers.csv",
            mime="text/csv"
        )

# ------------------------------------------------------------
# Customers/Products tab (add anywhere you like): Estimated Profit (Assumption)
# ------------------------------------------------------------

st.markdown("### 📌 Estimated Profit (Assumption)")
st.caption("This is NOT actual profit. It assumes a gross margin % on net sales (after discount, before tax).")

# 1️⃣ Choose how to group (product, country, or customer)
level = st.radio("Group by", ["product_name", "country", "customer_id"], horizontal=True)

# 2️⃣ Let user set the assumed margin percentage
# Streamlit slider returns a single float (e.g. 0.3 for 30%)
default_margin = 0.30  # 30%
st.write("Set an assumed gross margin (%)")
assumed_margin = st.slider("Default margin for all items", 0.0, 0.9, default_margin, 0.05)

# 3️⃣ Compute Net Sales (after discount, before tax)
if {"total_before_tax", level}.issubset(dff.columns):
    # Group net sales by chosen level (e.g. product or country)
    grp = (
        dff.groupby(level, observed=False)["total_before_tax"]
           .sum()
           .reset_index()
           .rename(columns={"total_before_tax": "Net Sales ($)"})
    )

    # Add assumed margin column (convert 0.3 → 30%)
    grp["Assumed Margin %"] = round(assumed_margin * 100, 0)

    # Calculate estimated profit using the assumed margin
    grp["Estimated Profit ($)"] = (grp["Net Sales ($)"] * assumed_margin).round(2)

    # 4️⃣ Compute total KPIs
    est_profit_total = grp["Estimated Profit ($)"].sum()
    net_sales_total = grp["Net Sales ($)"].sum()
    pct_profit_vs_sales = (est_profit_total / net_sales_total * 100) if net_sales_total > 0 else 0.0

    k1, k2 = st.columns(2)
    with k1:
        st.metric("Estimated Profit (All Groups)", f"${est_profit_total:,.0f}")
    with k2:
        st.metric("Est. Profit as % of Net Sales", f"{pct_profit_vs_sales:,.1f}%")

    # 5️⃣ Display top 10 by estimated profit
    top_est = grp.sort_values("Estimated Profit ($)", ascending=False).head(10)
    st.dataframe(top_est, use_container_width=True)
else:
    st.info("Need 'total_before_tax' and the selected grouping column.")



# ============================
# TAB D: PRODUCTS
# ============================
with tab_products:
    p1, p2 = st.columns((1, 1))

    # ----- LEFT: Top 10 Products by Revenue (Horizontal Bars) -----
    with p1:
        if {"product_name", "total_after_tax"} <= set(dff.columns):
            # Sum revenue for each product and take the top 10
            top_p = (
                dff.groupby("product_name", observed=False)["total_after_tax"]
                .sum()
                .sort_values(ascending=False)
                .head(10)
                .reset_index()
            )
            fig, ax = plt.subplots(figsize=(6, 3))
            # x=money, y=product so bars go horizontally (easier to read long names)
            sns.barplot(x="total_after_tax", y="product_name", data=top_p, palette="viridis", ax=ax)
            for cont in ax.containers:
                ax.bar_label(cont, labels=[f"${v:,.0f}" for v in cont.datavalues],
                             padding=2, fontsize=8)
            ax.set_title("Top 10 Products by Revenue")
            ax.set_xlabel("Revenue ($)")
            ax.set_ylabel("Product")
            st.pyplot(fig)
        else:
            st.info("Need product_name and total_after_tax.")

    # ----- RIGHT: Revenue (Bars) + Quantity (Line) on Twin Axes -----
    with p2:
        if {"product_name", "quantity", "total_after_tax"} <= set(dff.columns):
            # For each product, get total quantity sold and total revenue
            vol_rev = (
                dff.groupby("product_name", observed=False)[["quantity", "total_after_tax"]]
                .sum()
                .sort_values("total_after_tax", ascending=False)
                .head(10)
                .reset_index()
            )
            # Create the first axis (ax1) for revenue bars
            fig, ax1 = plt.subplots(figsize=(6, 3))
            sns.barplot(x="product_name", y="total_after_tax", data=vol_rev, color="#4C78A8", ax=ax1)
            ax1.set_ylabel("Revenue ($)", color="#4C78A8")
            ax1.tick_params(axis="y", labelcolor="#4C78A8")
            ax1.set_xlabel("Product")
            ax1.set_title("Top Products: Revenue & Quantity")
            ax1.tick_params(axis='x', rotation=45)

            # Create a second y-axis (ax2) that shares the same x-axis
            ax2 = ax1.twinx()
            # Plot a line of quantities on the second axis
            ax2.plot(vol_rev["product_name"], vol_rev["quantity"], color="#F58518", marker="o", linewidth=2, label="Quantity")
            ax2.set_ylabel("Quantity", color="#F58518")
            ax2.tick_params(axis="y", labelcolor="#F58518")

            # Merge legends from both axes and place them just outside the chart
            lines, labels = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax2.legend(lines + lines2, labels + labels2, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
            st.pyplot(fig)
        else:
            st.info("Need product_name, quantity, total_after_tax.")

# ============================================================
# TAB E: CATEGORY INSIGHTS  (Overall + Country Comparison)
# ============================================================
with tab_category:
    st.subheader("📊 Product Category Insights")
    st.caption("Explore total revenue and quantity sold across main product categories, and compare by country.")

    # --------------------------------------------------------
    # ✅ Overall Category Summary (uses current filters)
    #    Requires: product_category, total_after_tax, quantity
    # --------------------------------------------------------
    needed_overall = {"product_category", "total_after_tax", "quantity"}
    if needed_overall <= set(dff.columns):

        # 1) Aggregate overall revenue & quantity by category
        cat_summary = (
            dff.groupby("product_category", observed=False)[["total_after_tax", "quantity"]]
              .sum()
              .sort_values("total_after_tax", ascending=False)
              .reset_index()
        )

        # 2) Compute total revenue and each category's share of it
        total_revenue = float(cat_summary["total_after_tax"].sum())
        cat_summary["revenue_pct"] = (
            cat_summary["total_after_tax"] / total_revenue * 100
        ).round(2) if total_revenue > 0 else 0.0

        # 3) KPIs: Total revenue, top category, and its share
        k1, k2, k3 = st.columns(3)
        with k1:
            st.metric("Total Revenue", f"${total_revenue:,.0f}")
        with k2:
            top_cat = cat_summary.iloc[0]["product_category"] if not cat_summary.empty else "—"
            st.metric("Top Category", f"{top_cat}")
        with k3:
            pct_top = cat_summary.iloc[0]["revenue_pct"] if not cat_summary.empty else 0.0
            st.metric("% of Revenue from Top Category", f"{pct_top:.1f}%")

        # 4) Chart — Top Categories by Revenue
        fig1, ax1 = plt.subplots(figsize=(6, 3))
        sns.barplot(
            data=cat_summary,
            x="product_category",
            y="total_after_tax",
            palette="viridis",
            ax=ax1
        )
        if ax1.containers:
            ax1.bar_label(
            ax1.containers[0],
            labels=[f"${v:,.0f}" for v in ax1.containers[0].datavalues],
            padding=3
            )
        ax1.set_title("Top Product Categories by Revenue")
        ax1.set_xlabel("Category"); ax1.set_ylabel("Revenue ($)")
        plt.xticks(rotation=30)
        st.pyplot(fig1, use_container_width=True)

        st.markdown("---")

        # 5) Chart — Top Categories by Quantity Sold
        fig2, ax2 = plt.subplots(figsize=(6, 3))
        sns.barplot(
            data=cat_summary.sort_values("quantity", ascending=False),
            x="product_category",
            y="quantity",
            palette="crest",
            ax=ax2
        )
        if ax2.containers:
            ax2.bar_label(ax2.containers[0], padding=3)
        ax2.set_title("Top Product Categories by Quantity Sold")
        ax2.set_xlabel("Category"); ax2.set_ylabel("Units Sold")
        plt.xticks(rotation=30)
        st.pyplot(fig2, use_container_width=True)

        # 6) Data Table + Download
        st.markdown("#### 📋 Category Summary (Overall)")
        st.dataframe(cat_summary, use_container_width=True)
        csv_bytes = cat_summary.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Category Summary (CSV)",
            data=csv_bytes,
            file_name="category_summary.csv",
            mime="text/csv"
        )

    else:
        st.info("Need 'product_category', 'quantity', and 'total_after_tax' columns for the overall view.")

    # --------------------------------------------------------
    # 🌍 Country Comparison (same tab, below overall view)
    #    Adds: 'country' requirement
    # --------------------------------------------------------
    st.markdown("### 🌍 Category by Country (Comparison)")

    needed_country = {"country", "product_category", "total_after_tax", "quantity"}
    if needed_country <= set(dff.columns):

        # 1) Country dropdown (includes an 'All (overall)' option)
        country_list = sorted(dff["country"].dropna().unique().tolist())
        country_choice = st.selectbox(
            "Select a country to view category performance",
            options=["All (overall)"] + country_list,
            index=0
        )

        # 2) Apply country filter (or use all data if 'All')
        if country_choice == "All (overall)":
            dfc = dff.copy()
            scope_name = "All Countries"
        else:
            dfc = dff[dff["country"] == country_choice].copy()
            scope_name = country_choice

        # 3) Aggregate revenue & quantity by category for the chosen scope
        cat_country = (
            dfc.groupby("product_category", observed=False)[["total_after_tax", "quantity"]]
               .sum()
               .sort_values("total_after_tax", ascending=False)
               .reset_index()
        )

        # Handle empty results (e.g., filters too narrow)
        if cat_country.empty:
            st.info(f"No data available for: {scope_name}. Try widening filters.")
        else:
            # 4) KPIs for the chosen scope
            scope_revenue = float(cat_country["total_after_tax"].sum())
            top_row = cat_country.iloc[0]
            top_cat_name = top_row["product_category"]
            top_cat_share = (top_row["total_after_tax"] / scope_revenue * 100.0) if scope_revenue > 0 else 0.0

            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric(f"Total Revenue — {scope_name}", f"${scope_revenue:,.0f}")
            with c2:
                st.metric("Top Category", f"{top_cat_name}")
            with c3:
                st.metric("Top Category Share", f"{top_cat_share:.1f}%")

            # 5) Side-by-side charts (Revenue & Quantity)
            g1, g2 = st.columns(2)

            # Revenue by Category
            with g1:
                fig_rev, ax_rev = plt.subplots(figsize=(6, 3))
                sns.barplot(
                    data=cat_country,
                    x="product_category",
                    y="total_after_tax",
                    palette="viridis",
                    ax=ax_rev
                )
                if ax_rev.containers:
                    ax_rev.bar_label(
                        ax_rev.containers[0],
                        labels=[f"${v:,.0f}" for v in ax_rev.containers[0].datavalues],
                        padding=3, fontsize=8
                    )
                ax_rev.set_title(f"Revenue by Category — {scope_name}")
                ax_rev.set_xlabel("Category"); ax_rev.set_ylabel("Revenue ($)")
                plt.xticks(rotation=30)
                st.pyplot(fig_rev, use_container_width=True)

            # Units Sold by Category
            with g2:
                fig_qty, ax_qty = plt.subplots(figsize=(6, 3))
                sns.barplot(
                    data=cat_country.sort_values("quantity", ascending=False),
                    x="product_category",
                    y="quantity",
                    palette="crest",
                    ax=ax_qty
                )
                if ax_qty.containers:
                    ax_qty.bar_label(ax_qty.containers[0], padding=3, fontsize=8)
                ax_qty.set_title(f"Units Sold by Category — {scope_name}")
                ax_qty.set_xlabel("Category"); ax_qty.set_ylabel("Units Sold")
                plt.xticks(rotation=30)
                st.pyplot(fig_qty, use_container_width=True)

            # 6) Table + Download for the selected scope
            st.markdown("#### 📋 Category Breakdown")
            st.dataframe(cat_country, use_container_width=True)
            csv_scope = cat_country.to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"⬇️ Download Category Breakdown — {scope_name}",
                data=csv_scope,
                file_name=f"category_breakdown_{scope_name.replace(' ','_')}.csv",
                mime="text/csv"
            )

    else:
        st.info("Need 'country', 'product_category', 'quantity', and 'total_after_tax' columns for country comparison.")


# ============================
# TAB F: LOGISTICS
# ============================
with tab_logistics:
    l1, l2 = st.columns((1, 1))

    # ----- LEFT: Distribution of Shipping Delays (Histogram) -----
    with l1:
        if "ship_delay_days" in dff:
            fig, ax = plt.subplots(figsize=(6, 3))
            # histplot = break the values into bins (0–1, 1–2 days, etc.) and count how many orders in each
            sns.histplot(dff["ship_delay_days"], bins=16, kde=False, ax=ax)
            ax.set_title("Shipping Delay Distribution (days)")
            ax.set_xlabel("Days")
            ax.set_ylabel("Orders")
            st.pyplot(fig)
        else:
            st.info("Need ship_delay_days.")

    # ----- RIGHT: Average Delay by Product OR by Country (Bar) -----
    with l2:
        # A select box lets users choose how to group the delays
        opt = st.selectbox("Group shipping delay by:", ["product_name", "country"])
        if opt in dff.columns and "ship_delay_days" in dff:
            # Compute the mean delay for each product (or each country), sort high to low, keep top 10
            delay = (
                dff.groupby(opt, observed=False)["ship_delay_days"]
                .mean()
                .sort_values(ascending=False)
                .head(10)
                .reset_index()
            )
            fig, ax = plt.subplots(figsize=(6, 3))
            sns.barplot(x="ship_delay_days", y=opt, data=delay, palette="mako", ax=ax)
            # Put numbers like "3.5" at the end of each bar
            for cont in ax.containers:
                ax.bar_label(cont, fmt="%.1f", padding=2, fontsize=8)
            ax.set_title(f"Average Shipping Delay by {opt.replace('_',' ').title()}")
            ax.set_xlabel("Avg Delay (days)")
            st.pyplot(fig)
        else:
            st.info("Need ship_delay_days and the selected dimension.")

# ============================
# TAB G: FUTURE PROJECTION (SIMPLE ML)
# ============================
with tab_model:
    st.subheader("🤖 Predictive Modeling — Future Spending Projection")

    # We import scikit-learn tools here (inside the tab) so the app starts faster.
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, confusion_matrix

    # Choose some input columns (features) that we think affect spending.
    features = ["age", "income", "quantity", "discount", "tax"]

    # Keep only rows that have no missing values for the features and the target.
    # "target" here is total_after_tax (the thing we want to predict).
    df_model = dff.dropna(subset=features + ["total_after_tax"]).copy()
    X = df_model[features]            # X = inputs
    y = df_model["total_after_tax"]   # y = output we try to predict

    # --- (1) REGRESSION: Predict a number (spending) ---
    # Split data: 80% for training, 20% for testing (to check how good the model is)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42  # random_state makes results repeatable
    )

    # Pick a simple model: Linear Regression (fits a straight-line relationship)
    model_lr = LinearRegression()
    model_lr.fit(X_train, y_train)         # learn from the training data
    y_pred = model_lr.predict(X_test)      # predict on the test data (never seen before)

    # Evaluate the model:
    r2  = r2_score(y_test, y_pred)         # R² is between 0 and 1 (higher is better)
    mae = mean_absolute_error(y_test, y_pred)  # average absolute error in dollars

    st.markdown("### 🔹 Linear Regression Model")
    st.write(f"**R² Score:** {r2:.2f}")
    st.write(f"**Mean Absolute Error:** ${mae:,.2f}")

    # Small interactive demo: users pick values and we predict spend.
    st.markdown("#### Try your own values:")
    age_in      = st.slider("Age", 18, 70, 35)             # slider: min 18, max 70, default 35
    income_in   = st.number_input("Income ($)", 20000, 150000, 60000, step=5000)
    quantity_in = st.slider("Quantity", 1, 10, 3)
    discount_in = st.slider("Discount (%)", 0.0, 0.5, 0.1)
    tax_in      = st.slider("Tax (%)", 0.0, 0.1, 0.05)

    # The model expects a 2D list (rows x columns), so we wrap our 5 values in [ [ ... ] ]
    new_pred = model_lr.predict([[age_in, income_in, quantity_in, discount_in, tax_in]])[0]
    st.success(f"💰 Predicted Spending: ${new_pred:,.2f}")

    st.markdown("---")  # divider line

    # --- (2) CLASSIFICATION: Put spending into Low / Medium / High buckets ---
    st.markdown("### 🔹 Spending Category Classifier")

    # Turn a number (spend) into categories using cutoffs:
    # 0–1000 = Low, 1000–5000 = Medium, 5000+ = High
    df_model["spend_category"] = pd.cut(
        df_model["total_after_tax"],
        bins=[0, 1000, 5000, np.inf],
        labels=["Low", "Medium", "High"]
    )

    Xc = df_model[features]              # inputs are the same as before
    yc = df_model["spend_category"]      # the category label we want to predict

    # Train/test split again (fresh split for classification)
    X_train, X_test, y_train, y_test = train_test_split(
        Xc, yc, test_size=0.2, random_state=42
    )

    # Decision Tree = flowchart-like rules (easy to understand)
    clf = DecisionTreeClassifier(max_depth=4, random_state=42)  # shallow depth to reduce overfitting
    clf.fit(X_train, y_train)                                   # learn from training data
    y_pred_c = clf.predict(X_test)                              # predict categories on test set

    # Accuracy = percentage correct
    acc = accuracy_score(y_test, y_pred_c)
    st.write(f"**Accuracy:** {acc*100:.1f}%")

    # Confusion Matrix = table showing where the model got right/wrong among categories
    cm = confusion_matrix(y_test, y_pred_c, labels=["Low", "Medium", "High"])
    fig, ax = plt.subplots()
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Low", "Med", "High"],  # columns are predicted
        yticklabels=["Low", "Med", "High"],  # rows are actual
        ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

# ============================
# TAB H: EXPORT
# ============================
with tab_export:
    st.subheader("Download filtered dataset")
    st.caption("This exports exactly what you see after applying the filters.")

    # Convert the filtered DataFrame (dff) to CSV text (bytes) for download.
    csv_bytes = dff.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download CSV",          # button text
        data=csv_bytes,                   # the file contents
        file_name="filtered_dataset.csv", # what the downloaded file will be called
        mime="text/csv"                   # tells the browser it’s a CSV file
    )

    # Show a small preview table so users can confirm the data looks right.
    st.write("Preview:")
    st.dataframe(dff.head(100))          # interactive table with scrolling/sorting
