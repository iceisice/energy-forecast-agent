import os
import re
import glob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class RAGEngine:
    def __init__(self, docs_path="docs"):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.docs_path = os.path.join(base_dir, docs_path)
        self.chunks = []
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        self.tfidf_matrix = None
        self._load_and_index()

    def _clean_markdown(self, text: str) -> str:
        text = re.sub(r'#{1,6}\s*(.+)', r'[\1]', text)
        text = text.replace('**', '')
        lines = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if line.startswith(("  *", "\t*", "  -", "\t-")):
                cleaned = re.sub(r'^[\*\-]\s*', '  └ ', stripped)
                lines.append(cleaned)
            elif stripped.startswith(("*", "-")):
                cleaned = re.sub(r'^[\*\-]\s*', '• ', stripped)
                lines.append(cleaned)
            else:
                lines.append(stripped)
        return "\n".join(lines)

    def _load_and_index(self):
        md_files = glob.glob(os.path.join(self.docs_path, "*.md"))
        for file_path in md_files:
            filename = os.path.basename(file_path)
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            # 빈 줄(\n\n) 대신 '## ' 섹션 단위로 청킹하여 제목과 본문 리스트가 분리되지 않도록 유지
            raw_sections = re.split(r'\n(?=##\s)', content)
            for sec in raw_sections:
                sec = sec.strip()
                # 제목이나 한 줄짜리 서문(60자 미만)만 있는 조각은 제외
                if len(sec) < 60 or "\n" not in sec:
                    continue
                cleaned_sec = self._clean_markdown(sec)
                self.chunks.append(f"[{filename}]\n{cleaned_sec}")

        if self.chunks:
            self.tfidf_matrix = self.vectorizer.fit_transform(self.chunks)

    def search(self, query: str, k: int = 3) -> list[str]:
        if not self.chunks or self.tfidf_matrix is None:
            return []
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        top_indices = scores.argsort()[::-1][:k]
        return [self.chunks[i] for i in top_indices if scores[i] > 0.05]