# NLP 自然語言處理 (115 S1) - 課程專案

本專案為 NLP 課程開發環境與實作練習區。

---

## 開發者資訊 (Developer Info)
* **學號**：U12627031
* **姓名**：黃一展

## 硬體與環境狀態 (Environment Setup)
* **PyTorch 執行環境**：Windows CPU

---

## 課程任務清單 (Task Checklist)

### Week 2：開發環境與專案架構初始化
請在完成下列任務後，將 `[ ]` 改為 `[x]`：
- [x] 成功建立 GitHub 帳號並 Clone 本專案至本機端。
- [x] 成功建立 `.venv` 虛擬環境，並透過 `.gitignore` 隱藏底層檔案。
- [x] 成功於虛擬環境內安裝通用套件清單 (`requirements.txt`) 與專屬硬體版本的 PyTorch。
- [x] 更新本 README 文件，填寫學號、姓名與 PyTorch 環境狀態。
- [x] 成功使用 Git 完成 `commit` 並 `push` 同步至 GitHub 雲端。

### Week 4 / 8: Data Ingestion & Topology-Aware Chunking
- [x] **環境建置與版控防護**：更新 `.gitignore` 成功阻擋原始 PDF 與暫存 JSON，並保留 `.keep` 目錄結構。
- [x] **資料擷取與合併**：任務 1-A 頁首頁尾清除、1-B 雙語標題合併、1-C 雙語條文合併 (完成者分別打勾)。
  - [x] 1-A
  - [x] 1-B
  - [x] 1-C
- [x] **結構健全度 (Mechanical Sanity)**：
  - [x] 拓撲錨定率
  - [x] 運用「中位數 (Median)」計算文本長度。
- [x] **語意品質 (Semantic Quality)**：
  - [x] (選修) 成功計算 Shannon Information Entropy (夏農資訊熵)，比較 Cleaned 與 Raw 資料的中位數資訊熵。
- [x] **觀測儀表板與報告**：
  - [x] 成功繪製 4 拼圖資料觀測儀表板 (4-Panel Dashboard)。
  - [x] 成功將核心評估指標匯出為根目錄下的 `metrics.json`。

### Week 10: 從計數到向量：關鍵字檢索 vs 語意檢索 (Keyword vs Dense Retrieval)
- [x] **環境設定與相依性更新**：
  - 更新 `requirements.txt`（新增 `jieba`, `rank_bm25`, `scikit-learn`, `sentence-transformers`）
  - 更新 `.gitignore`（設定忽略 `models/` 與 `data/embeddings/` 大型權重與向量檔案）
  - 執行 `notebooks/10_setup.ipynb`，完成 `BAAI/bge-small-zh-v1.5` 模型載入與 345 個 chunks 向量編碼。
- [x] **關鍵字檢索與語意檢索實作**：
  - 任務 1-A & 1-B：jieba 中文斷詞、TF-IDF 稀疏矩陣檢索、BM25 Okapi 檢索（完成 TODO 1 & 2）。
  - 任務 2-A & 2-B：實作 Cosine 相似度函式（TODO 3）與 Sentence-Transformers Dense 語意檢索（TODO 4 & 5）。
- [x] **檢索效果評估與反思**：
  - 任務 3-A & 3-B：針對 10 個標準校規問題進行檢索比對，完成人工評估 `hit@3` 指標（TODO 6）。
  - 任務 3-C：自訂 2 個情境問題（關鍵字優勢題 vs 語意優勢題）並給予原理分析（TODO 7）。
  - 完成 3 題檢索反思問答，探討口語化查詢、chunk 切割影響及混合檢索（Hybrid Search）之實務價值。
- [x] **產出物匯出與紀錄**：
  - 匯出根目錄下的 `week10_retrieval_comparison.json` 評估報告。
  - 完成 `AI_USAGE.md` Week 10 AI 工具使用與查證記錄。

### Week 12: Chunking Strategies & Vector Index
- [x] **依結構切塊**：執行 `src/rechunk_v2.py`，產生 `data/processed_v2/`（策略 C、D）
- [x] **固定長度 + 重疊**：完成 `fixed_chunks`（策略 B）
- [x] **向量索引**：儲存 `data/embeddings/week12_v2_emb.npy`（策略 D，第 14 週使用）
- [x] **自動評估**：完成 `hit_at_k`、`topk_chars`，比較 4 種策略
  | 策略 | hit@3 | hit@5 |
  |---|---|---|
  | A 第8週 | 0.75 | 0.79 |
  | B 固定長度+重疊 | 0.67 | 0.83 |
  | C 依條文(無標題) | 0.67 | 0.83 |
  | D 依條文+標題 | 0.71 | 0.88 |
- [x] **自己出題**：2 題，看 A、B、D 的排名
- [ ] (選做) 改一個設定再比較一次

### Week 13: API Key Setup Check（停課週作業）
- [x] **環境與相依套件**：安裝 `openai` 與 `python-dotenv` 並更新 `requirements.txt`。
- [x] **金鑰與版控防護**：於本機建立 `.env` 存放 `GROQ_API_KEY`，確認 `.gitignore` 已忽略 `.env` 且未遭 Git 追蹤。
- [x] **LLM 連線與幻覺驗證**：執行 `notebooks/13_api_check.ipynb`，通過 Groq (`openai/gpt-oss-120b`) 連線測試，驗證無檢索條文時模型可能產生校規幻覺。
- [x] **產出物與紀錄**：匯出 `week13_api_check.json`，並更新 `AI_USAGE.md` Week 13 段落。

### Week 14: RAG Pipeline
- [x] **檢索 R**：`retrieve`，用第 12 週的索引（策略 D）取前 5 名
- [x] **組合提示 A**：`build_prompt`，只送中文 `embed_text`
- [x] **生成 G**：Groq `openai/gpt-oss-120b`，引用條號、找不到就說找不到
- [x] **11 題測試**：答對 5 / 8，校規沒有時說找不到 3 / 3
- [x] **自己出 3 題並親自查證**
- [x] （自學，12/27 前）Streamlit 網頁介面 `app/app.py`（已客製化開發者資訊、`top_k` 滑桿、3 個範例問題快速按鈕、多輪聊天紀錄與來源條文展開，並儲存 `app/screenshot.png`）
  - **執行方式**（於專案根目錄啟動 `.venv`）：
    ```bash
    pip install -r requirements.txt
    streamlit run app/app.py
    ```

### Week 15: Final Technical Challenge Report（期末技術挑戰報告）
- [x] **抽題與驗證**：執行 `notebooks/15_final_questions.ipynb`（`SEED: MAPLE699`、驗證碼 `fdd0f1f9`），產出 `week15_final_questions.json`。
- [x] **報告撰寫與實測查證**：完成 `FINAL_REPORT.md`（切塊評估、2 題指定問題與 `find()` 原文查證、第 3 節重複／單變因小實驗、第 4 節提示詞注入測試）。
- [x] **AI 協作紀錄**：更新 `AI_USAGE.md` Week 15 段落。
