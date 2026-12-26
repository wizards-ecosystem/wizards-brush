from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from backend.app import canvas
from backend.app.problems import RequestError


class TestPlaceholderPairs(TestCase):
    def test_missing_layer_preserves_existing_pair_but_checks_new_masks(self):
        source, mask, other, small, same_size = range(1, 6)
        sizes = {source: 8, mask: 8, other: 4, small: 4, same_size: 8}
        trash = set()

        def get_asset(key, *, include_deleted=False):
            if key in sizes and (include_deleted or key not in trash):
                return SimpleNamespace(kind="image", width=sizes[key], height=sizes[key])
            return None

        doc = canvas.parse({
            "width": 8, "height": 8,
            "layers": [
                {"id": "layer", "asset_id": source, "mask_id": mask, "lineage": {"job_id": 42}},
                {"id": "other", "asset_id": other},
            ],
        })

        def changed(mask_id, *, index=0):
            new = doc.model_copy(deep=True)
            new.layers[index].mask_id = mask_id
            return new

        with patch.object(canvas.db, "get_asset", side_effect=get_asset):
            canvas._check_assets(doc, None)
            trash.add(source)
            with self.assertRaises(RequestError) as exc:
                canvas._check_assets(changed(small), doc)
            assert (exc.exception.status_code, exc.exception.code) == (400, "invalid_mask")
            with self.assertRaises(RequestError) as exc:
                canvas._check_assets(changed(999), doc)
            assert (exc.exception.status_code, exc.exception.field) == (404, "document.layers.0.mask_id")
            canvas._check_assets(changed(same_size), doc)
            del sizes[source]
            reordered = doc.model_copy(deep=True)
            reordered.layers.reverse()
            canvas._check_assets(reordered, doc)
            assert reordered.layers[1] == doc.layers[0]
            canvas._check_assets(changed(None), doc)
            with self.assertRaises(RequestError) as exc:
                canvas._check_assets(changed(same_size), doc)
            assert (exc.exception.status_code, exc.exception.field) == (404, "document.layers.0.asset_id")
            sizes[source] = 8
            trash.clear()
            trash.add(mask)
            canvas._check_assets(doc, doc)
            with self.assertRaises(RequestError) as exc:
                canvas._check_assets(changed(mask, index=1), doc)
            assert (exc.exception.status_code, exc.exception.field) == (404, "document.layers.1.mask_id")
            trash.clear()
            canvas._check_assets(doc, doc)
            with self.assertRaises(RequestError) as exc:
                canvas._check_assets(changed(small), doc)
            assert exc.exception.code == "invalid_mask"
