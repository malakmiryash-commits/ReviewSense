# ReviewSense — Project Specification

**Project title:** User Review Sentiment & Aspect Grouping  
**Project type:** Academic Machine Learning micro-project  
**Primary algorithm:** Gaussian Mixture Model (GMM)  
**Development target:** Local prototype in 2–3 days

---

# 1. Product Requirements Document (PRD)

## 1.1 Problem
Product reviews often contain opinions about several features in one sentence. A single overall sentiment label can hide this detail. ReviewSense analyses reviews, identifies product aspects and their associated opinions, and groups similar reviews using GMM.

## 1.2 Target users
- Students and educators demonstrating text-mining concepts.
- Product or customer-feedback analysts.
- People who want a quick summary of a small set of product reviews.

## 1.3 Goals
- Accept individual reviews and batches of reviews.
- Identify positive, negative, and neutral sentiment.
- Identify a small set of product aspects and related opinion phrases.
- Use GMM to discover groups in numerical review representations.
- Present understandable results and visual summaries.

## 1.4 Core features
1. Manual review input.
2. CSV upload for batch analysis.
3. Text cleaning and validation.
4. Sentiment analysis.
5. Aspect and opinion extraction.
6. TF-IDF feature extraction.
7. GMM clustering, including cluster membership probabilities.
8. Dashboard with summary statistics and charts.

## 1.5 MVP scope
Build only the features listed above. Support English-language product reviews and a small demonstration dataset. The application runs locally.

## 1.6 User stories
- As a user, I can enter a review and see its sentiment and detected aspects.
- As a user, I can upload a CSV and analyse multiple reviews.
- As a user, I can see how reviews are grouped by GMM.
- As a user, I can inspect cluster summaries and sentiment/aspect charts.
- As a user, I receive a clear message when input is invalid or cannot be analysed.

## 1.7 Success metrics
- The app starts and completes an analysis without crashing on valid sample inputs.
- Valid CSV files are loaded and processed.
- Sentiment and aspect outputs are shown for supported examples.
- GMM is trained on review-derived numerical features and returns cluster labels and membership probabilities.
- Charts reflect the current analysis results.
- The team can explain the pipeline and its limitations.

## 1.8 Assumptions
- Reviews are in English.
- CSV input contains a column named `review_text` (case-insensitive matching may be supported).
- The MVP uses a predefined aspect vocabulary suitable for the chosen product category.
- A sufficiently large and varied set of reviews is needed for meaningful clustering.
- The app is used locally for demonstration.

## 1.9 Risks and mitigations
- **Small or repetitive dataset:** use a varied sample dataset; show a helpful message if there are too few usable reviews.
- **Aspect not detected:** describe aspect extraction as vocabulary/rule-based in the MVP and make the supported aspects visible.
- **Mixed sentiment:** report sentiment at review/aspect level where possible; do not force one label to represent every opinion.
- **Unclear clusters:** show representative terms/reviews and explain that cluster IDs are machine-generated groups, not predefined categories.
- **AI-generated integration errors:** implement and test modules in stages.

## 1.10 Out of scope
- Live Amazon or other e-commerce integration.
- Web scraping.
- User accounts, authentication, or roles.
- Database or cloud hosting.
- Mobile application.
- Deep-learning model training.
- Production-scale analytics.

## 1.11 Acceptance criteria
The MVP is accepted when a user can enter one review or upload a valid CSV, run analysis, view sentiment and aspect results, see GMM cluster assignments/probabilities for a batch, and view charts. Invalid input must produce understandable messages.

---

# 2. Software Requirements Specification (SRS)

## 2.1 Functional requirements

- **FR-01 — Manual input:** Accept a non-empty English review through a text area.
- **FR-02 — CSV upload:** Accept a `.csv` file containing a `review_text` column.
- **FR-03 — Validation:** Reject empty text, missing review columns, empty files, and files with no usable reviews.
- **FR-04 — Preprocessing:** Trim whitespace, handle missing values, and prepare text consistently for downstream processing. Preserve the original review for display.
- **FR-05 — Sentiment:** Return a positive, negative, or neutral label and the sentiment score from the selected sentiment method.
- **FR-06 — Aspect extraction:** Detect supported aspects and associated opinion terms/phrases using a transparent, lightweight method.
- **FR-07 — Vectorization:** Convert cleaned review text to numeric TF-IDF features.
- **FR-08 — Dimensionality reduction:** Apply TruncatedSVD when appropriate to reduce sparse TF-IDF features to a manageable dense representation for GMM.
- **FR-09 — GMM clustering:** Fit a GaussianMixture model on the reduced review features and return a cluster assignment and posterior membership probabilities for each review.
- **FR-10 — Dashboard:** Display review counts, sentiment distribution, aspect-level results, cluster sizes, and a cluster visualization where feasible.
- **FR-11 — Results export (optional):** Allow the user to download analysed rows as CSV only if time permits.

## 2.2 User roles and permissions
The MVP has one local user role: **Visitor**. Visitors can submit reviews, upload a CSV, run analysis, and view/download results. No account or permission management is required.

## 2.3 Business rules
- GMM is an unsupervised clustering algorithm; it does not itself assign positive/negative sentiment or human-readable aspect names.
- Sentiment analysis and aspect extraction are separate supporting components.
- GMM must use numerical features derived from review text; cluster assignments must not be hard-coded.
- GMM posterior probabilities represent membership in model clusters, **not sentiment confidence**.
- Cluster IDs are arbitrary. Interpret clusters using representative reviews and/or top terms, not by assuming a fixed meaning for each ID.
- If the dataset is too small or unsuitable for the selected number of components, show a clear message rather than presenting unreliable output.

## 2.4 Data requirements
**Input**
- Manual text review, or
- CSV file with required `review_text` column.
- Optional `review_id` column; generate row identifiers if absent.

**Per-review output**
- Original review.
- Cleaned review.
- Sentiment label and score.
- Detected aspects and opinion phrases, when available.
- GMM cluster ID and membership probabilities for batch clustering.

**Storage**
- No database. Process data in memory. The user-provided CSV may be used as input; do not persist uploaded content unnecessarily.

## 2.5 Validations
- Accept CSV only.
- Require the `review_text` column.
- Ignore or report blank/missing review rows.
- Require at least one usable review for sentiment/aspect analysis.
- Require enough usable reviews and feature variation for GMM; validate the number of samples against the number of mixture components.
- Handle text that produces an empty TF-IDF vocabulary.
- Handle duplicate and extremely short reviews gracefully.

## 2.6 Authentication and authorization
No authentication or authorization is required for this local, single-user academic MVP.

## 2.7 Error handling and edge cases
- Empty manual input: show a validation message.
- Wrong file type or malformed CSV: show a readable error.
- Missing `review_text` column: explain the required column name.
- All rows blank: ask for a file containing usable reviews.
- Too few reviews for GMM: disable clustering or show why it cannot run.
- Empty vocabulary: explain that more descriptive review text is needed.
- Missing NLTK resources, if used: provide a clear setup error or download the required resource through the documented setup process.
- Unexpected processing error: show a short user-facing message; keep technical details in the development console.

## 2.8 Security and privacy
- Process uploads locally.
- Do not execute uploaded file contents.
- Do not request personal or sensitive information.
- Avoid retaining uploaded review data after the session ends.
- Set a reasonable upload-size limit.

## 2.9 Performance requirements
- Target a few hundred to a few thousand short reviews on a typical student laptop.
- Show a loading indicator during batch processing.
- Avoid unnecessarily large models or external services.
- Do not promise a fixed processing time across different machines.

## 2.10 Acceptance criteria
Each functional requirement must be testable. The MVP passes when valid sample reviews and a valid CSV can be processed, outputs are displayed, GMM results are generated from actual model fitting, and invalid/edge-case inputs produce understandable feedback.

---

# 3. System Architecture Document

## 3.1 Recommended technology stack

| Layer | Technology | Purpose |
|---|---|---|
| Language | Python | Application and ML logic |
| UI | Streamlit | Local web interface |
| Data handling | Pandas, NumPy | CSV and tabular processing |
| Text processing | NLTK or lightweight Python utilities | Text preparation |
| Sentiment | VADER (NLTK) | English sentiment scoring |
| Aspect extraction | Rule/keyword-based aspect-opinion matching | Lightweight aspect detection |
| Feature extraction | Scikit-learn TF-IDF | Convert text to numeric vectors |
| Dimensionality reduction | Scikit-learn TruncatedSVD | Reduce sparse features when needed |
| Clustering | Scikit-learn GaussianMixture | Unsupervised soft clustering |
| Charts | Plotly | Interactive visualizations |
| Storage | In-memory; local CSV input | No database required |

Use the simplest reliable implementation. Avoid adding a separate frontend, API server, or database.

## 3.2 Components
1. **Streamlit UI:** accepts input and displays results.
2. **Input/data handler:** loads manual text or CSV and validates it.
3. **Preprocessing module:** normalizes text while preserving original text.
4. **Sentiment module:** calculates sentiment label and score.
5. **Aspect module:** detects supported aspects and related opinion phrases.
6. **Vectorization module:** creates TF-IDF features.
7. **GMM module:** optionally reduces features, fits GMM, and returns labels/probabilities.
8. **Visualization module:** prepares charts and cluster summaries.

## 3.3 Data flow
**Sentiment/aspect path:** Input reviews → validation → preprocessing → sentiment analysis and aspect extraction.

**Clustering path:** Input reviews → validation → preprocessing → TF-IDF → optional TruncatedSVD → GMM → cluster IDs and posterior probabilities.

**Presentation path:** Combine per-review outputs → dashboard tables, summaries, and charts.

For a single manually entered review, show sentiment and aspects. GMM clustering should run on a batch of reviews or a suitable reference dataset; do not fit a meaningful GMM to one review.

## 3.4 APIs and database
- No external APIs.
- No backend REST API.
- No database.
- Use local CSV files and in-memory data structures.

## 3.5 Security
Follow the local processing and upload validation requirements in the SRS. Do not execute uploaded files or expose file paths or stack traces in the UI.

## 3.6 Deployment
Run locally with:

```bash
streamlit run app.py
```

Provide a `requirements.txt` and concise setup instructions.

## 3.7 Monitoring and scalability
No production monitoring is needed for this academic prototype. Keep modules separated and show useful console errors during development. The design may be extended later, but scalability work is outside the MVP.

---

# 4. UI/UX Document

## 4.1 Design principles
- Clean, modern, professional analytics dashboard.
- Prioritize readability and clear results.
- Keep navigation and actions obvious.
- Avoid decorative elements that distract from analysis.
- Use consistent spacing, typography, and chart styles.

## 4.2 Navigation
Use a simple sidebar or top navigation:
- Home
- Analyse Reviews
- Results / Dashboard

GMM details can be a section within Results rather than a separate complex page.

## 4.3 Screens

### Screen 1 — Home
- ReviewSense name and short description.
- Brief explanation of the workflow.
- Button or navigation link to start analysis.

### Screen 2 — Analyse Reviews
- Text area for one review.
- CSV upload control for batch reviews.
- Clear instruction that CSV must contain `review_text`.
- Analyse button.
- Loading indicator while processing.

### Screen 3 — Results
- Overall sentiment label and score for manual input.
- Detected aspects and opinion phrases.
- For batch input: sentiment summary and results table.
- GMM cluster ID and membership probabilities for each review.

### Screen 4 — Dashboard
- Total usable reviews.
- Sentiment distribution chart.
- Aspect frequency or aspect-level sentiment chart.
- GMM cluster-size chart.
- Optional 2D cluster visualization if dimensionality reduction supports it.
- Representative reviews or top terms for each cluster.

## 4.4 Components and interactions
- Text area with placeholder example.
- CSV uploader with file-type guidance.
- Analyse button disabled or guarded when input is missing.
- Results table with clear column labels.
- Charts with titles and legends.
- Optional download button for result CSV.

## 4.5 States
- **Empty:** explain how to enter a review or upload a CSV.
- **Loading:** show progress/status while analysis runs.
- **Success:** show results and charts.
- **Validation error:** explain what needs to be corrected.
- **Processing error:** show a friendly message without a stack trace.

## 4.6 Visual style
- Light neutral background.
- Dark navy headings and text.
- Blue as the primary accent.
- Green, red, and amber for positive, negative, and neutral sentiment.
- Do not rely on colour alone; include text labels/icons.
- Use readable sans-serif typography, consistent spacing, and restrained card styling.

## 4.7 Responsive behavior and accessibility
- Support typical laptop screens and narrower browser windows.
- Stack cards and charts vertically on narrow screens.
- Maintain readable contrast and font sizes.
- Label all controls and charts clearly.
- Ensure sentiment is identifiable without colour.

---

# 5. Development Plan

## 5.1 Priority

**P0 — Must have**
- Project setup and sample dataset.
- Manual review input and CSV upload.
- Input validation and preprocessing.
- Sentiment analysis.
- Aspect extraction.
- TF-IDF feature extraction.
- GMM clustering with posterior probabilities.
- Results table and basic dashboard.
- Error handling and demonstration tests.

**P1 — Only if time permits**
- Download results as CSV.
- Additional chart styling.
- Optional 2D cluster visualization.

## 5.2 Roadmap

### Phase 1 — Setup and data
- Create project structure and virtual environment.
- Install dependencies.
- Prepare a small, varied English product-review CSV.
- Confirm the required `review_text` column.

### Phase 2 — Analysis modules
- Implement and test input validation/preprocessing.
- Implement sentiment analysis.
- Implement aspect-opinion extraction.
- Implement TF-IDF and GMM pipeline.
- Test modules independently.

### Phase 3 — UI and integration
- Build Streamlit input screens.
- Connect analysis modules.
- Display tables, summaries, and charts.
- Add loading, empty, and error states.

### Phase 4 — Testing and bug fixing
- Test positive, negative, neutral, and mixed reviews.
- Test valid and invalid CSV files.
- Test blank rows, duplicates, short text, and insufficient data.
- Verify GMM labels and posterior probabilities come from model predictions.
- Fix integration and UI errors.

### Phase 5 — Final demonstration
- Run the app from a clean setup.
- Capture screenshots.
- Prepare a short explanation of the pipeline, GMM, results, and limitations.
- Complete README and presentation.

## 5.3 Dependencies
- Data validation and preprocessing precede analysis.
- TF-IDF features are required before GMM.
- Sentiment and aspect modules can be developed independently.
- Dashboard integration depends on stable module outputs.

## 5.4 Suggested team split
- **Developer 1:** dataset, input handling, and preprocessing.
- **Developer 2:** sentiment analysis and aspect extraction.
- **Developer 3:** TF-IDF, GMM, Streamlit integration, and final testing.
- **Member 4:** presentation, diagrams, documentation, and screenshots gathered from the developers.

All members should understand the complete workflow and be able to explain the GMM component.

## 5.5 Definition of Done
The MVP is done when:
1. The app starts locally using the documented command.
2. A user can analyse a manual review.
3. A user can upload and analyse a valid CSV.
4. Sentiment and supported aspects are displayed.
5. GMM is fitted on actual review-derived numeric features for a suitable batch.
6. Cluster assignments and posterior membership probabilities are displayed.
7. Dashboard charts reflect the current data.
8. Invalid inputs and insufficient data are handled clearly.
9. The team can explain the method, outputs, and limitations.

## 5.6 Timebox
- **Day 1:** setup, dataset, preprocessing, sentiment/aspect modules, initial GMM pipeline.
- **Day 2:** integrate GMM and Streamlit, build dashboard, test and fix bugs.
- **Day 3 (if available):** final regression test, screenshots, README, and presentation.

Protect the working MVP first. Do not start optional features until all P0 requirements work.
