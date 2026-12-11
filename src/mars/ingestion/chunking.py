from typing import Any
import tiktoken


class HierarchicalTextChunker:
    def __init__(
        self,
        parent_target_tokens: int = 1200,
        parent_max_tokens: int = 1600,
        child_target_tokens: int = 200,
        child_strict_max_tokens: int = 250,
        child_overlap_tokens: int = 20,
        model_encoding: str = "o200k_base",
    ):
        if child_strict_max_tokens < child_target_tokens:
            raise ValueError("child_strict_max_tokens must be >= child_target_tokens")
        if parent_max_tokens < parent_target_tokens:
            raise ValueError("parent_max_tokens must be >= parent_target_tokens")

        self.parent_target_tokens = parent_target_tokens
        self.parent_max_tokens = parent_max_tokens
        self.child_target_tokens = child_target_tokens
        self.child_strict_max_tokens = child_strict_max_tokens
        self.child_overlap_tokens = child_overlap_tokens
        self.encoding = tiktoken.get_encoding(model_encoding)

    def _split_text_into_children(self, parent_text: str, title: str | None) -> list[str]:
        """Splits a single Parent text block into token-bounded Child strings."""
        paragraphs = [p.strip() for p in parent_text.split("\n\n") if p.strip()]
        if not paragraphs:
            return []

        children: list[str] = []
        current_tokens: list[int] = []

        # Prepend section title context to child chunks for stronger standalone retrieval
        title_prefix = f"{title}\n" if title else ""
        title_tokens = self.encoding.encode(title_prefix) if title_prefix else []

        def flush_child():
            nonlocal current_tokens
            if current_tokens:
                text = self.encoding.decode(current_tokens).strip()
                if text:
                    children.append(text)
                current_tokens = []

        for idx, para in enumerate(paragraphs):
            para_with_sep = para + "\n\n"
            para_tokens = self.encoding.encode(para_with_sep)

            # Start new buffer with title prefix (except if para already IS the title)
            if not current_tokens:
                if idx > 0 and title_tokens and len(title_tokens) < self.child_target_tokens // 2:
                    current_tokens.extend(title_tokens)

            if len(current_tokens) + len(para_tokens) <= self.child_strict_max_tokens:
                current_tokens.extend(para_tokens)
                if len(current_tokens) >= self.child_target_tokens:
                    flush_child()
            else:
                # Flush existing accumulated paragraphs before handling oversized paragraph
                if current_tokens and current_tokens != title_tokens:
                    flush_child()
                    if idx > 0 and title_tokens and len(title_tokens) < self.child_target_tokens // 2:
                        current_tokens.extend(title_tokens)

                # If single paragraph still exceeds strict max, slice with stride overlap
                if len(current_tokens) + len(para_tokens) > self.child_strict_max_tokens:
                    combined = current_tokens + para_tokens
                    current_tokens = []
                    stride = max(1, self.child_target_tokens - self.child_overlap_tokens)
                    for i in range(0, len(combined), stride):
                        slice_toks = combined[i : i + self.child_target_tokens]
                        decoded = self.encoding.decode(slice_toks).strip()
                        if decoded:
                            children.append(decoded)
                        if i + self.child_target_tokens >= len(combined):
                            break
                else:
                    current_tokens.extend(para_tokens)
                    if len(current_tokens) >= self.child_target_tokens:
                        flush_child()

        flush_child()
        return children

    def build_text_parents(self, text_items: list[dict]) -> list[dict[str, Any]]:
        """
        Groups sequential text elements by `Title` (and max parent token budget) into
        Parent blocks, then generates Child sub-chunks for each Parent.
        """
        parents: list[dict[str, Any]] = []
        active_title: str | None = None
        current_parent: dict[str, Any] | None = None

        def flush_parent():
            nonlocal current_parent
            if current_parent and current_parent["content"].strip():
                content = current_parent["content"].strip()
                current_parent["content"] = content
                current_parent["token_count"] = len(self.encoding.encode(content))
                current_parent["children"] = self._split_text_into_children(
                    content, current_parent["active_title"]
                )
                parents.append(current_parent)
            current_parent = None

        for item in text_items:
            raw_text = item.get("text", "").strip()
            if not raw_text:
                continue

            item_type = item.get("type")
            meta = item.get("metadata", {})
            page_num = meta.get("page_number") or 1
            seq_order = item["sequence_order"]
            section_path = item.get("section_path", [])

            text_block = raw_text + "\n\n"
            block_tokens = len(self.encoding.encode(text_block))

            # New section title starts a fresh Parent
            if item_type == "Title":
                flush_parent()
                active_title = raw_text
                current_parent = {
                    "modality": "text",
                    "sequence_order": seq_order,
                    "page_start": page_num,
                    "page_end": page_num,
                    "section_path": section_path,
                    "bbox": None,
                    "content": text_block,
                    "asset_uri": None,
                    "asset_phash": None,
                    "token_count": block_tokens,
                    "active_title": active_title,
                    "metadata": {},
                }
                continue

            # If no active parent or adding this block exceeds parent_max_tokens, flush & start new
            if current_parent is None or (
                current_parent["token_count"] + block_tokens > self.parent_max_tokens
                and current_parent["token_count"] > 0
            ):
                flush_parent()
                initial_header = f"{active_title}\n\n" if active_title else ""
                header_tokens = len(self.encoding.encode(initial_header)) if initial_header else 0
                current_parent = {
                    "modality": "text",
                    "sequence_order": seq_order,
                    "page_start": page_num,
                    "page_end": page_num,
                    "section_path": section_path,
                    "bbox": None,
                    "content": initial_header,
                    "asset_uri": None,
                    "asset_phash": None,
                    "token_count": header_tokens,
                    "active_title": active_title,
                    "metadata": {},
                }

            current_parent["content"] += text_block
            current_parent["token_count"] += block_tokens
            current_parent["page_start"] = min(current_parent["page_start"], page_num)
            current_parent["page_end"] = max(current_parent["page_end"], page_num)

            if current_parent["token_count"] >= self.parent_target_tokens:
                flush_parent()

        flush_parent()
        return parents