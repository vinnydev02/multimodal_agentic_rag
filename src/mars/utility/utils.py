import base64
import io
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import imagehash
from PIL import Image

logger = logging.getLogger(__name__)


class ImageUtil:
    @staticmethod
    def extract_normalized_bbox(element: dict) -> dict[str, Any] | None:
        """Converts Unstructured 4-point polygon into normalized ParentNode.bbox JSONB."""
        coords = element.get("metadata", {}).get("coordinates", {})
        points = coords.get("points")
        if not points:
            return None
        xs = [float(pt[0]) for pt in points]
        ys = [float(pt[1]) for pt in points]
        return {
            "x0": min(xs),
            "y0": min(ys),
            "x1": max(xs),
            "y1": max(ys),
            "layout_width": coords.get("layout_width"),
            "layout_height": coords.get("layout_height"),
        }

    @staticmethod
    def _get_bbox_tuple(img_dict: dict) -> tuple[float, float, float, float]:
        bbox = ImageUtil.extract_normalized_bbox(img_dict)
        if not bbox:
            return (0.0, 0.0, 0.0, 0.0)
        return (bbox["x0"], bbox["y0"], bbox["x1"], bbox["y1"])

    @staticmethod
    def _is_contained(
        inner_box: tuple[float, float, float, float],
        outer_box: tuple[float, float, float, float],
        tolerance: float = 5.0,
    ) -> bool:
        ix_min, iy_min, ix_max, iy_max = inner_box
        ox_min, oy_min, ox_max, oy_max = outer_box
        return (
            ix_min >= ox_min - tolerance
            and iy_min >= oy_min - tolerance
            and ix_max <= ox_max + tolerance
            and iy_max <= oy_max + tolerance
        )

    @staticmethod
    def remove_cropped_duplicates(images: list[dict]) -> list[dict]:
        """Filters out cropped images nested inside a larger image on the same page."""
        images_by_page = defaultdict(list)
        for idx, img in enumerate(images):
            page = img.get("metadata", {}).get("page_number")
            images_by_page[page].append((idx, ImageUtil._get_bbox_tuple(img)))

        indices_to_remove = set()

        for page, img_list in images_by_page.items():
            for i in range(len(img_list)):
                idx_a, box_a = img_list[i]
                area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])

                for j in range(len(img_list)):
                    if i == j:
                        continue
                    idx_b, box_b = img_list[j]
                    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])

                    if area_a < area_b and ImageUtil._is_contained(box_a, box_b):
                        indices_to_remove.add(idx_a)
                        logger.info(
                            f"Filtered nested crop on page {page} (element_id={images[idx_a].get('element_id')})"
                        )
                        break

        return [img for idx, img in enumerate(images) if idx not in indices_to_remove]

    @staticmethod
    def filter_boilerplate_and_hash(
        images: list[dict],
        min_width: int = 80,
        min_height: int = 80,
        max_repeat_in_doc: int = 2,
    ) -> list[dict]:
        """
        1. Drops tiny icons/dividers (< min_width x min_height).
        2. Computes 16-char hex pHash for every valid image.
        3. Drops repeating boilerplate logos/headers appearing > max_repeat_in_doc times.
        """
        valid_candidates: list[dict] = []
        phash_counts: dict[str, int] = defaultdict(int)

        for img in images:
            meta = img.get("metadata", {})
            b64_data = meta.get("image_base64")
            if not b64_data:
                continue

            raw_bytes = base64.b64decode(b64_data)
            with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                width, height = pil_img.size
                if width < min_width or height < min_height:
                    logger.info(
                        f"Skipped tiny image ({width}x{height}px) on page {meta.get('page_number')}"
                    )
                    continue

                phash_str = str(imagehash.phash(pil_img))  # 16-char hex string
                meta["asset_phash"] = phash_str
                meta["image_dimensions"] = {"width": width, "height": height}
                phash_counts[phash_str] += 1
                valid_candidates.append(img)

        # Filter out logos/watermarks repeated across pages
        filtered: list[dict] = []
        for img in valid_candidates:
            phash_str = img["metadata"]["asset_phash"]
            if phash_counts[phash_str] > max_repeat_in_doc:
                logger.info(
                    f"Filtered repeating boilerplate image (phash={phash_str}, count={phash_counts[phash_str]})"
                )
                continue
            filtered.append(img)

        return filtered

    @staticmethod
    def save_base64_images(
        images: list[dict],
        base_storage_dir: Path,
        tenant_id: str,
        document_id: str,
        pop_base64: bool = False,
    ) -> list[dict]:
        """
        Saves images to `{base_storage_dir}/{tenant_id}/{document_id}/images/...`
        and writes the portable relative `asset_uri` into metadata.
        """
        rel_dir = Path(tenant_id) / document_id / "images"
        abs_dir = base_storage_dir / rel_dir
        abs_dir.mkdir(parents=True, exist_ok=True)

        for idx, img in enumerate(images, start=1):
            meta = img["metadata"]
            b64_data = meta.get("image_base64")
            if not b64_data:
                continue

            page_num = meta.get("page_number", 0)
            element_id = str(img.get("element_id", idx))[:8]
            ext = "png" if meta.get("image_mime_type") == "image/png" else "jpg"
            filename = f"figure-p{page_num}-{element_id}.{ext}"

            abs_path = abs_dir / filename
            with open(abs_path, "wb") as f:
                f.write(base64.b64decode(b64_data))

            # Store portable URI (works identically for local disk or S3/Blob bucket)
            meta["asset_uri"] = (rel_dir / filename).as_posix()

            if pop_base64:
                meta.pop("image_base64", None)
                meta.pop("image_mime_type", None)

        return images