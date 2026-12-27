import io
import json
import zipfile

from PIL import Image

from backend.app import db
from backend.app.config import settings
from backend.app.models import VariantItem, VariantSet
from backend.app.variant_sets import store


def test_variant_write_refusals_preserve_historical_recipe_items_and_zip(client):
    recipe = {"version": 1, "sources": [], "stages": [{"operation": "image_local", "prompt": "a lighthouse"}]}
    saved = store.save_recipe("saved original", "", recipe)
    path = settings.images_dir / "retirement-test.png"
    Image.new("RGB", (8, 8)).save(path)
    asset = db.add_asset("image", path, width=8, height=8, generator="image_local", meta={})
    with db.session() as data:
        row = VariantSet(name="Finished", group_id="vset-retirement", status="done",
                         recipe_id=saved.id, recipe_json=json.dumps(recipe))
        data.add(row)
        data.flush()
        sid = row.id
        data.add(VariantItem(set_id=sid, state=store.SUCCEEDED,
                             asset_ids_json=json.dumps([asset.id]), output_name="original.png"))
        data.commit()

    for method, url in (
        ("POST", "/api/variant-sets"), ("POST", "/api/variant-sets/preview"),
        ("POST", f"/api/variant-sets/{sid}/retry"),
        ("DELETE", f"/api/variant-sets/{sid}"),
        ("POST", f"/api/variant-recipes/{saved.id}/clone"),
        ("DELETE", f"/api/variant-recipes/{saved.id}"),
    ):
        response = client.request(method, url)
        assert response.status_code == 410, response.text
        assert response.json()["code"] == "variant_authoring_retired"

    detail = client.get(f"/api/variant-sets/{sid}").json()
    assert detail["recipe"] == recipe and detail["items"][0]["asset_ids"] == [asset.id]
    assert client.get(f"/api/variant-recipes/{saved.id}").json()["recipe"] == recipe
    response = client.post(f"/api/variant-sets/{sid}/export")
    assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as result:
        assert result.read("original.png") == path.read_bytes()
