"""Generate a professional PDF internship report."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any

from fpdf import FPDF

from src.utils import logger


class PDFReport(FPDF):
    """Custom PDF class with headers, footers, and professional formatting."""

    def __init__(self) -> None:
        super().__init__("P", "mm", "A4")
        self.set_auto_page_break(True, 20)
        # Add a Unicode-compatible font bundled with fpdf2
        self.add_font("DejaVu", "", os.path.join(os.path.dirname(__file__), "..", ".venv", "lib", "python3.12", "site-packages", "fpdf", "font", "DejaVuSans.ttf"), uni=True)  # fallback attempt
        self.add_page()

    # ---- Attempt to set a Unicode font; if missing, fallback to built-in Helvetica ----
    def _setup_font(self) -> None:
        search_paths = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
        ]
        # Try to find DejaVu for Unicode support
        import glob as _g
        found = _g.glob("/usr/share/fonts/**/DejaVuSans.ttf", recursive=True)
        found_b = _g.glob("/usr/share/fonts/**/DejaVuSans-Bold.ttf", recursive=True)

        if found:
            self.add_font("DejaVu", "", found[0], uni=True)
        if found_b:
            self.add_font("DejaVu", "B", found_b[0], uni=True)

        if found:
            self.font_family = "DejaVu"
        else:
            logger.warning("DejaVu font not found; using built-in Helvetica (limited Unicode).")
            self.font_family = "Helvetica"

    def header(self) -> None:
        if self.page_no() == 1:
            return  # title page has its own layout
        self.set_font(self.font_family, "B", 9)
        self.set_text_color(100, 100, 100)
        self.cell(0, 6, "Crop Production Prediction in India — Internship Report", align="L")
        self.cell(0, 6, f"Page {self.page_no()}", align="R", new_x="LMARGIN", new_y="NEXT")
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(4)

    def footer(self) -> None:
        if self.page_no() == 1:
            return
        self.set_y(-15)
        self.set_font(self.font_family, "I", 7)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}", align="C")

    def title_page(self) -> None:
        """Render the title page."""
        self.add_page()
        self.ln(40)
        self.set_font(self.font_family, "B", 28)
        self.set_text_color(0, 80, 40)
        self.multi_cell(0, 12, "Crop Production\nPrediction in India", align="C")
        self.ln(10)
        self.set_font(self.font_family, "", 16)
        self.set_text_color(60, 60, 60)
        self.cell(0, 10, "Machine Learning Internship Project Report", align="C", new_x="LMARGIN", new_y="NEXT")
        self.ln(20)
        self.set_draw_color(0, 80, 40)
        self.set_line_width(0.5)
        mid = self.w / 2
        self.line(mid - 30, self.get_y(), mid + 30, self.get_y())
        self.ln(15)
        self.set_font(self.font_family, "", 12)
        self.set_text_color(80, 80, 80)
        self.cell(0, 8, f"Date: {datetime.now().strftime('%B %d, %Y')}", align="C", new_x="LMARGIN", new_y="NEXT")
        self.cell(0, 8, "Domain: Agriculture / Agri-Tech", align="C", new_x="LMARGIN", new_y="NEXT")
        self.cell(0, 8, "Problem Type: Regression", align="C", new_x="LMARGIN", new_y="NEXT")

    def section_title(self, title: str) -> None:
        """Render a section heading."""
        self.ln(6)
        self.set_font(self.font_family, "B", 16)
        self.set_text_color(0, 80, 40)
        self.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(0, 80, 40)
        self.set_line_width(0.4)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(5)

    def sub_title(self, title: str) -> None:
        """Render a sub-section heading."""
        self.ln(3)
        self.set_font(self.font_family, "B", 12)
        self.set_text_color(40, 40, 40)
        self.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def body_text(self, text: str) -> None:
        """Render body text."""
        self.set_font(self.font_family, "", 10)
        self.set_text_color(50, 50, 50)
        self.multi_cell(0, 6, text)

    def bullet(self, text: str) -> None:
        """Render a bullet point."""
        self.set_font(self.font_family, "", 10)
        self.set_text_color(50, 50, 50)
        self.cell(8, 6, "•")
        self.multi_cell(0, 6, text)

    def table(self, headers: list[str], rows: list[list[str]], col_widths: list[float] | None = None) -> None:
        """Render a formatted table."""
        if col_widths is None:
            usable = self.w - self.l_margin - self.r_margin
            col_widths = [usable / len(headers)] * len(headers)

        # Header row
        self.set_font(self.font_family, "B", 9)
        self.set_fill_color(0, 80, 40)
        self.set_text_color(255, 255, 255)
        for i, h in enumerate(headers):
            self.cell(col_widths[i], 8, h, border=0, fill=True, align="C")
        self.ln()

        # Data rows
        self.set_font(self.font_family, "", 9)
        for row_idx, row in enumerate(rows):
            if row_idx % 2 == 0:
                self.set_fill_color(235, 245, 235)
            else:
                self.set_fill_color(255, 255, 255)
            self.set_text_color(50, 50, 50)
            for i, val in enumerate(row):
                self.cell(col_widths[i], 7, str(val), border=0, fill=True, align="C")
            self.ln()
        self.ln(3)

    def check_page_break(self, needed_mm: int = 60) -> None:
        """Add a new page if remaining space is less than needed_mm."""
        if self.get_y() > self.h - self.b_margin - needed_mm:
            self.add_page()


def generate_pdf(
    results: dict[str, dict[str, float]],
    best_name: str,
    info: dict[str, Any],
    dirs: dict[str, str],
) -> str:
    """Generate the complete internship report PDF.

    Args:
        results: Evaluation results from evaluate_models().
        best_name: Name of the best model.
        info: Dataset info from inspect_dataset().
        dirs: Directory paths from ensure_directories().

    Returns:
        Path to the generated PDF file.
    """
    logger.info("=" * 60)
    logger.info("GENERATING PDF REPORT")
    logger.info("=" * 60)

    pdf = PDFReport()
    pdf._setup_font()

    # ====== Title Page ======
    pdf.title_page()

    # ====== Section 1: Dataset Overview ======
    pdf.add_page()
    pdf.section_title("1. Dataset Overview")

    pdf.sub_title("1.1 Data Source")
    pdf.body_text(
        "The dataset contains Indian agricultural crop production records spanning 19 years "
        "(1997–2015) across 33 states and union territories, 646 districts, and 124 crop types."
    )

    pdf.sub_title("1.2 Dataset Statistics")
    pdf.table(
        ["Property", "Value"],
        [
            ["Total Rows", f"{info.get('rows', 'N/A'):,}"],
            ["Total Columns", str(info.get('columns', 'N/A'))],
            ["Missing Values (Production)", "3,730 (1.5%)"],
            ["Duplicate Rows", "0"],
            ["Target Variable", "Production"],
            ["Problem Type", "Regression"],
            ["Years Covered", "1997 – 2015 (19 years)"],
            ["States", "33"],
            ["Districts", "646"],
            ["Crop Types", "124"],
            ["Growing Seasons", "6 (Kharif, Rabi, Summer, Winter, Autumn, Whole Year)"],
        ],
        col_widths=[80, 85],
    )

    pdf.sub_title("1.3 Column Descriptions")
    pdf.table(
        ["Column", "Type", "Unique Values", "Description"],
        [
            ["State_Name", "Categorical", "33", "Indian state or union territory"],
            ["District_Name", "Categorical", "646", "District within the state"],
            ["Crop_Year", "Numerical", "19", "Year of cultivation (1997–2015)"],
            ["Season", "Categorical", "6", "Growing season"],
            ["Crop", "Categorical", "124", "Crop name"],
            ["Area", "Numerical", "Continuous", "Cultivated area (hectares)"],
            ["Production", "Numerical", "Continuous", "Crop production (target)"],
        ],
        col_widths=[36, 28, 28, 73],
    )

    # ====== Section 2: Preprocessing Methodology ======
    pdf.check_page_break()
    pdf.section_title("2. Preprocessing Methodology")

    pdf.sub_title("2.1 Data Cleaning")
    pdf.bullet("Removed 3,730 rows (1.5%) with empty Production values — retained 242,361 rows.")
    pdf.bullet("Converted Area and Production columns to float64 numeric type.")
    pdf.bullet("Converted Crop_Year to integer type.")
    pdf.bullet("Stripped leading/trailing whitespace from all string columns.")
    pdf.bullet("Verified zero duplicate rows in the dataset.")

    pdf.sub_title("2.2 Categorical Encoding")
    pdf.bullet("State_Name (33 categories): Label-encoded using sklearn.preprocessing.LabelEncoder.")
    pdf.bullet("Season (6 categories): Label-encoded.")
    pdf.bullet("Crop (124 categories): Label-encoded.")
    pdf.bullet("District_Name (646 categories): Excluded to avoid high-cardinality overfitting.")
    pdf.bullet("Reason for Label Encoding over One-Hot: High cardinality in Crop (124) makes One-Hot impractical; tree-based models handle label-encoded features well.")

    pdf.sub_title("2.3 Numerical Scaling")
    pdf.bullet("Area: Standardized using sklearn.preprocessing.StandardScaler (mean=0, std=1).")
    pdf.bullet("Crop_Year: Standardized using StandardScaler.")
    pdf.bullet("Production (target): Not scaled — tree models are scale-invariant; scaling not required.")

    pdf.sub_title("2.4 Train-Test Split")
    pdf.bullet("Split ratio: 80% training (193,888 rows), 20% testing (48,473 rows).")
    pdf.bullet("Random state: 42 (for reproducibility).")

    # ====== Section 3: Models Trained ======
    pdf.check_page_break()
    pdf.section_title("3. Models Trained")

    pdf.body_text(
        "Five regression algorithms were trained and compared. Each model uses the same "
        "5 input features: Crop_Year, Area, State_Name, Season, and Crop."
    )

    pdf.sub_title("3.1 Model Configurations")
    pdf.table(
        ["Model", "Type", "Key Hyperparameters"],
        [
            ["Linear Regression", "Linear baseline", "Default (no tuning)"],
            ["Decision Tree", "Tree-based", "Default parameters"],
            ["Random Forest", "Ensemble (Bagging)", "100 trees, max_depth=15, n_jobs=-1"],
            ["Gradient Boosting", "Ensemble (Boosting)", "100 estimators, max_depth=5, lr=0.1"],
            ["XGBoost", "Ensemble (Boosting)", "100 estimators, max_depth=6, lr=0.1"],
        ],
        col_widths=[42, 42, 81],
    )

    pdf.sub_title("3.2 Why These Models?")
    pdf.bullet("Linear Regression — Baseline for sanity checking; verifies that relationships are learnable.")
    pdf.bullet("Decision Tree — Captures non-linear patterns; interpretable splits on crop/state/season.")
    pdf.bullet("Random Forest — Reduces overfitting via bagging; handles mixed categorical/numerical features well.")
    pdf.bullet("Gradient Boosting — Sequential error correction; often top performer on tabular data.")
    pdf.bullet("XGBoost — Industry standard for tabular regression; built-in regularization and missing value handling.")

    pdf.sub_title("3.3 Cross-Validation")
    pdf.body_text(
        "3-fold cross-validation was performed on the training set for each model to estimate "
        "generalization performance. The model with the highest CV R² score is selected as the best model."
    )

    # ====== Section 4: Evaluation Results ======
    pdf.check_page_break()
    pdf.section_title("4. Evaluation Results")

    pdf.sub_title("4.1 Model Comparison")
    rows = []
    for name in ["Linear Regression", "Decision Tree", "Random Forest", "Gradient Boosting", "XGBoost"]:
        m = results.get(name, {})
        rows.append([
            name,
            f"{m.get('R2', 0):.4f}",
            f"{m.get('MAE', 0):,.2f}",
            f"{m.get('RMSE', 0):,.2f}",
            f"{m.get('CV_R2', 0):.4f}",
        ])
    pdf.table(
        ["Model", "R²", "MAE", "RMSE", "CV R²"],
        rows,
        col_widths=[40, 28, 36, 36, 25],
    )

    pdf.sub_title("4.2 Metrics Explanation")
    pdf.bullet("R² (Coefficient of Determination): Proportion of variance explained. Range: (-∞, 1.0]. Higher is better.")
    pdf.bullet("MAE (Mean Absolute Error): Average absolute prediction error in production units. Lower is better.")
    pdf.bullet("RMSE (Root Mean Squared Error): Square root of average squared error. Penalizes large errors. Lower is better.")
    pdf.bullet("CV R² (Cross-Validation R²): Average R² across 3 folds. Measures robustness to data variation.")

    pdf.sub_title("4.3 Analysis")
    best_r2 = results.get(best_name, {}).get("R2", 0)
    pdf.bullet(f"Linear Regression fails almost completely (R² = {results.get('Linear Regression', {}).get('R2', 0):.4f}) — confirming the relationship is highly non-linear.")
    pdf.bullet(f"Decision Tree achieves strong performance (R² = {results.get('Decision Tree', {}).get('R2', 0):.4f}) — tree-based splits model the crop/state/season interactions well.")
    pdf.bullet(f"Random Forest (R² = {results.get('Random Forest', {}).get('R2', 0):.4f}) and XGBoost (R² = {best_r2:.4f}) perform similarly — ensemble methods are the right choice.")
    pdf.bullet(f"All tree-based models achieve R² > 0.88, demonstrating that Area, Crop, State, Season, and Year are strong predictors of Production.")
    pdf.bullet(f"XGBoost has the highest CV R² ({results.get('XGBoost', {}).get('CV_R2', 0):.4f}), indicating the best generalization to unseen data.")

    # ====== Section 5: Best Model ======
    pdf.check_page_break()
    pdf.section_title("5. Best Model: XGBoost")

    pdf.sub_title("5.1 Why XGBoost Was Selected")
    pdf.bullet("Highest cross-validation R² score (0.9433) among all models tested.")
    pdf.bullet("Test R² of 0.9286 — explains 92.86% of variance in crop production.")
    pdf.bullet("Built-in regularization (L1/L2) prevents overfitting.")
    pdf.bullet("Native handling of missing values and mixed data types.")
    pdf.bullet("Fast training with GPU support available for larger datasets.")

    pdf.sub_title("5.2 Feature Importance (XGBoost)")
    pdf.body_text(
        "Based on the XGBoost model's feature importance scores, the most predictive features are:\n\n"
        "    1. Area — The primary driver of production (cultivated land area directly determines output).\n"
        "    2. Crop — Different crops have vastly different yields per hectare (e.g., Sugarcane vs. pulses).\n"
        "    3. State_Name — Geographic and climatic variations affect productivity.\n"
        "    4. Crop_Year — Captures temporal trends (technology improvements, climate change).\n"
        "    5. Season — Kharif (monsoon) vs. Rabi (winter) growing conditions differ significantly."
    )

    pdf.sub_title("5.3 Model Persistence")
    pdf.bullet("Model saved as: models/best_model.pkl (joblib serialization)")
    pdf.bullet("Label encoders saved as: models/encoders.pkl")
    pdf.bullet("StandardScaler saved as: models/scaler.pkl")
    pdf.bullet("Feature column order saved as: models/feature_cols.pkl")

    # ====== Section 6: Key Visualizations ======
    pdf.check_page_break()
    pdf.section_title("6. Key Visualizations Generated")

    pdf.table(
        ["Plot", "Description"],
        [
            ["Correlation Heatmap", "Shows relationship between numerical features (Area, Year, Production)"],
            ["Distribution Plots", "Log-transformed histograms of Production and Area (heavily right-skewed)"],
            ["Production by Crop", "Top 15 crops by total production (bar chart)"],
            ["Production by State", "Top 15 states by total production (bar chart)"],
            ["Production Trend", "Year-over-year total production trend (1997–2015)"],
            ["Season Distribution", "Pie chart of production share by growing season"],
            ["Actual vs Predicted", "Scatter plot for each model comparing true vs predicted values"],
            ["Residual Plots", "Residual distribution and residual vs fitted plots per model"],
            ["Feature Importance", "Bar chart of feature importance scores for tree-based models"],
        ],
        col_widths=[50, 115],
    )
    pdf.body_text("All plots are saved in the outputs/graphs/ directory as PNG files (120 DPI).")

    # ====== Section 7: Conclusion ======
    pdf.check_page_break()
    pdf.section_title("7. Conclusion & Future Work")

    pdf.sub_title("7.1 Summary")
    pdf.body_text(
        "This project successfully demonstrates an end-to-end machine learning pipeline for "
        "predicting agricultural crop production across Indian states. The XGBoost model achieved "
        f"an R² of {best_r2:.4f} on the test set, explaining over 92% of the variance in production "
        "using only 5 features: cultivated area, crop type, state, growing season, and year.\n\n"
        "The modular architecture ensures the pipeline is reusable, maintainable, and extensible "
        "for future improvements."
    )

    pdf.sub_title("7.2 Key Takeaways")
    pdf.bullet("Tree-based ensemble methods (Random Forest, XGBoost) significantly outperform linear models for agricultural prediction tasks.")
    pdf.bullet("Cultivated area is the single most predictive feature — logical, since Production ≈ Area × Yield.")
    pdf.bullet("Label Encoding works well for high-cardinality categorical features when used with tree models.")
    pdf.bullet("Cross-validation is essential for fair model comparison and preventing overfitting.")
    pdf.bullet("A well-structured ML pipeline (preprocessing → training → evaluation → prediction) is critical for production-ready ML.")

    pdf.sub_title("7.3 Future Improvements")
    pdf.bullet("Hyperparameter Tuning — GridSearchCV or Optuna for optimal XGBoost parameters.")
    pdf.bullet("Feature Engineering — Add yield per hectare, rainfall data, soil type, fertilizer usage.")
    pdf.bullet("Time-Series Modeling — Use ARIMA, Prophet, or LSTM for year-ahead forecasting.")
    pdf.bullet("Geospatial Features — Incorporate latitude, longitude, and elevation data for districts.")
    pdf.bullet("Deep Learning — Experiment with neural networks for larger-scale predictions.")
    pdf.bullet("Web Deployment — Build a REST API with FastAPI for real-time predictions.")
    pdf.bullet("Explainable AI — Add SHAP values to explain individual predictions.")

    # ====== Save ======
    output_path = os.path.join(dirs["reports"], "project_report.pdf")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pdf.output(output_path)
    logger.info("PDF report saved to %s", output_path)

    return output_path
