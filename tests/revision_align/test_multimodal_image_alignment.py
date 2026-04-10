from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import model_revision_align.multimodal_aligner as mm
from model_revision_align.multimodal_aligner import align_images


def _img(image_id: str, image_name: str, order_index: int, heading_path, md5: str, caption=None):
    return SimpleNamespace(
        image_id=image_id,
        image_name=f"/word/media/{image_name}",
        order_index=order_index,
        heading_path=list(heading_path),
        caption=caption,
        raw_meta={"content_md5": md5, "image_bytes": md5.encode("utf-8"), "byte_size": 100},
    )


def test_exact_same_image_with_empty_captions_is_not_modified():
    old_images = [_img("img_0", "image1.png", 10, ["A"], "same-md5")]
    new_images = [_img("img_0n", "image1.png", 10, ["A"], "same-md5")]

    matches = align_images(old_images, new_images)

    assert len(matches) == 1
    assert matches[0].relation == "match"


def test_exact_same_image_shifted_by_inserted_figure_stays_paired():
    old_images = [
        _img("img_0", "image1.png", 15, ["研究"], "md5-a"),
        _img("img_1", "image2.png", 107, ["Results", "3.3"], "md5-b"),
        _img("img_2", "image3.png", 114, ["Results", "3.4"], "md5-c"),
    ]
    new_images = [
        _img("img_new", "imageX.png", 20, ["研究", "2.1"], "md5-new"),
        _img("img_0n", "image1.png", 15, ["研究"], "md5-a"),
        _img("img_1n", "image3.png", 97, ["Results", "3.3"], "md5-b"),
        _img("img_2n", "image4.png", 104, ["Results", "3.4"], "md5-c"),
    ]

    matches = align_images(old_images, new_images)
    by_old = {m.old_id: m for m in matches if m.old_id}

    assert by_old["img_0"].relation == "match"
    assert by_old["img_1"].new_id == "img_1n"
    assert by_old["img_1"].relation == "match"
    assert by_old["img_2"].new_id == "img_2n"
    assert by_old["img_2"].relation == "match"
    assert any(m.relation == "add" and m.new_id == "img_new" for m in matches)


def test_nonexact_images_prefer_same_path_for_modified_pairing():
    old_images = [
        _img("img_old_keep", "image4.png", 119, ["Results", "5.5"], "old-keep"),
        _img("img_old_delete", "image5.png", 123, ["Results", "5.6"], "old-delete"),
    ]
    new_images = [
        _img("img_new_mod", "image5.png", 109, ["Results", "5.5"], "new-mod"),
    ]

    scores = [
        [0.71],
        [0.72],
    ]
    breakdown = [
        [{"visual": 0.66, "exact": 0.0, "name": 1.0, "caption": 1.0, "path": 1.0, "size": 1.0, "order": 0.55}],
        [{"visual": 0.68, "exact": 0.0, "name": 1.0, "caption": 1.0, "path": 0.75, "size": 1.0, "order": 0.55}],
    ]
    visuals = [
        [0.66],
        [0.68],
    ]

    with patch.object(mm, "_build_image_matrices", return_value=(scores, breakdown, visuals)), \
         patch.object(mm, "_admissible_image_pairs", return_value=[[True], [True]]), \
         patch.object(mm, "_image_exact_match_candidates", return_value=[]), \
         patch.object(mm, "_classify_image_relation", return_value="modified"):
        matches = align_images(old_images, new_images)

    by_old = {m.old_id: m for m in matches if m.old_id}

    assert by_old["img_old_keep"].relation == "modified"
    assert by_old["img_old_keep"].new_id == "img_new_mod"
    assert by_old["img_old_delete"].relation == "delete"
