# 📋 ReviewSense: Test, Results & Fixes Summary Report

**Project:** ReviewSense (Academic ML Micro-Project: Review Sentiment & Aspect Grouping)  
**Scope:** Phase 4 Quality Assurance, Integration Verification & Edge-Case Hardening  
**Status:** ✅ **All 17 Tests Passing (100% Pass Rate)**

---

## 1. Executive Summary

To ensure **ReviewSense** is reliable and ready for demonstration, we put the entire system through automated testing. We tested normal user behavior (uploading clean reviews and viewing charts) as well as unexpected or extreme inputs (blank files, foreign languages, duplicate text, and corrupted data).

Across all tests, the application never crashed. When given invalid inputs, it displays clear, user-friendly guidance instead of raw technical errors.

```
Total Tests Executed : 17
Total Passed          : 17
Total Failed          : 0
Overall Pass Rate     : 100%
Total Execution Time  : ~3.8 seconds
```

---

## 2. Test Suites Overview

We organized our automated tests into two main suites:

### Suite A: System Integration Tests (`tests/test_app_integration.py`)
Verified that the different pieces of the application communicate properly:
1. **Text Cleaning**: Strips out URLs, email addresses, and invalid symbols while keeping the original text safe for display.
2. **Review Validation**: Rejects empty inputs and reviews that are too short to analyze.
3. **CSV File Loading**: Automatically detects `review_text` columns (even with different capitalizations) and creates unique IDs.
4. **Sentiment Analysis**: Accurately classifies reviews into **Positive**, **Negative**, or **Neutral** using VADER.
5. **Aspect Extraction**: Accurately finds mentions of product features (Sound, Battery, Ergonomics, etc.) and analyzes sentiment per feature.
6. **Machine Learning Soft Clustering**: Fits the Gaussian Mixture Model (GMM) and calculates posterior probabilities ($\gamma_{ik}$) that correctly add up to 100%.
7. **Interactive Charts**: Generates all 5 Plotly charts (donuts, bar charts, 2D scatter plots, and histograms) without errors.

### Suite B: Formal Edge-Case Tests (`tests/test_edge_cases.py`)
Tested 10 tricky scenarios to make sure the app handles unusual or bad data gracefully:

| # | Edge Case Tested | What We Tested | What the App Does (Result) | Status |
|---|---|---|---|:---:|
| **1** | **Empty or Blank Reviews** | User enters spaces, tabs, or leaves the box empty. | Shows a clean warning: *"Review text cannot be empty."* Defaults sentiment to Neutral and stops processing. | ✅ **PASS** |
| **2** | **Extremely Short Reviews** | Reviews with only 1 word (e.g., *"Good"*, *"Bad"*, *"ok"*). | Rejects with: *"Review is too short. Please enter a meaningful review with at least 2 words."* | ✅ **PASS** |
| **3** | **Duplicate Reviews** | A CSV containing 12 identical reviews. | GMM model groups them together without mathematical crashes and preserves total review counts. | ✅ **PASS** |
| **4** | **Empty CSV Files** | 0-byte files, files with only whitespace, or files with only a header. | Friendly notification: *"The uploaded CSV file is empty (0 bytes or no columns)."* | ✅ **PASS** |
| **5** | **Missing Review Column** | A CSV with columns like `name` and `rating`, but no review text. | Clear explanation: *"Missing required column 'review_text'. Found columns: ['name', 'rating']."* | ✅ **PASS** |
| **6** | **Stop-Word-Only Reviews** | Reviews made of only filler words (e.g., *"the is an in"*, *"by for on at"*). | Catches the empty vocabulary and explains: *"The input reviews contain only stop words or symbols."* | ✅ **PASS** |
| **7** | **Dataset Smaller than Clusters** | Asking for 3 clusters when only 2 reviews were provided. | Prevents model fitting and explains: *"Number of usable reviews (2) is less than the requested number of clusters (3)."* | ✅ **PASS** |
| **8** | **Invalid Data Types** | Passing numbers (`12345`), booleans, or lists into functions. | Rejects non-string inputs safely without crashing. | ✅ **PASS** |
| **9** | **Non-English & Emojis** | Pure foreign text (Chinese, Hindi, Arabic), pure emojis (`😀🔥`), or symbols (`!@#$`). | Non-standard characters are filtered out; if no English words remain, prompts the user for usable text. | ✅ **PASS** |
| **10** | **Missing / Corrupted Rows** | Spreadsheets with `NaN`, blanks, or broken rows mixed with good reviews. | Discards the damaged rows automatically and processes all remaining valid reviews. | ✅ **PASS** |

---

## 3. Genuine Bugs Found & How We Fixed Them

During our testing, we identified several real bugs in the code and resolved them:

### 1. Fix for Non-Text Inputs (Numbers & Empty Values)
* **What was broken:** If someone entered a number instead of text, the code tried to call a text-trimming function (`.strip()`) on a number, causing the program to crash with an `AttributeError`.
* **How we fixed it:** We added a type check (`isinstance(text, str)`) in [`src/preprocessing.py`](file:///C:/ReviewSense/src/preprocessing.py#L41) so the validator immediately rejects non-text inputs safely.

### 2. Fix for Empty (0-Byte) CSV Uploads
* **What was broken:** Uploading an empty 0-byte file triggered a low-level error from the Pandas library (`EmptyDataError`) that looked like a technical crash.
* **How we fixed it:** We caught this specific Pandas error in [`src/preprocessing.py`](file:///C:/ReviewSense/src/preprocessing.py#L76) and converted it into a plain English message: *"The uploaded CSV file is empty (0 bytes or no columns)."*

### 3. Fix for Missing Spreadsheet Values (`NaN` / `null`)
* **What was broken:** When reading a spreadsheet with blank cells, Pandas turns empty cells into the literal text `"nan"`. This string could trick the system into thinking someone typed the word "nan".
* **How we fixed it:** We added explicit filtering in [`src/preprocessing.py`](file:///C:/ReviewSense/src/preprocessing.py#L110) that purges blank cells and literal `"nan"`, `"null"`, and `"none"` values before processing text.

### 4. Fix for Stop-Word-Only Text
* **What was broken:** If a set of reviews contained only common English filler words (like *"the"*, *"is"*, *"at"*), the text feature builder crashed before reaching our safety checks.
* **How we fixed it:** We wrapped the feature extractor in [`src/clustering.py`](file:///C:/ReviewSense/src/clustering.py#L62) in a safety handler to intercept the error and deliver our clear message: *"TF-IDF vocabulary is empty. The input reviews contain only stop words or symbols."*

### 5. Fix for Conflicting Opinions in One Sentence ("A, but B")
* **What was broken:** When a review had two opposite opinions in one sentence (e.g., *"The battery life is incredible, but the earcups hurt"*), the second negative half overpowered the first half, mislabeling the battery as negative.
* **How we fixed it:** In [`src/aspects.py`](file:///C:/ReviewSense/src/aspects.py#L88), we upgraded the sentence parser to split on contrast words like *"but"* and *"however"*. This isolates each feature into its own clause so both the battery and the earcups get their correct, independent sentiment.

### 6. Crash Protection for the Web Interface
* **What was broken:** If an unexpected mathematical error occurred during batch clustering, Streamlit could display an unhandled error screen with a full code traceback.
* **How we fixed it:** In [`app.py`](file:///C:/ReviewSense/app.py#L540), we wrapped the batch processing engine in error boundaries. Any problem now appears as a clean red notification banner inside the page, keeping the user interface intact.

---

## 4. Current Limitations (What ReviewSense Does Not Do)

These are expected design boundaries for this academic micro-project:

1. **English Language Only:** The system is built for English-language feedback. While foreign text with mixed English words is supported, pure foreign scripts or emoji-only entries are filtered out.
2. **Dataset Size for Clustering:** GMM soft clustering is designed for collections of reviews. While the system can technically run on as few as 3 reviews, it produces the most meaningful groupings when given at least 15–20 varied reviews.
3. **Unsupervised Topic Discovery:** The GMM algorithm groups reviews mathematically based on word overlap; it does not name the topics itself. The dashboard helps users interpret these groups by displaying defining keywords and high-confidence example reviews.

---

## 5. Verification Commands

To re-run the full automated test suite at any time:

```bash
python -m unittest discover -s tests -p "test_*.py"
```

To launch the web application:

```bash
streamlit run app.py
```
