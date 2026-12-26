from __future__ import annotations

import asyncio
import uuid

from backend.app import db
from backend.app.models import VariantSet
from backend.app.variant_sets import operations, service, store
from backend.app.variant_sets.recipe import RecipeSpec, compile_recipe, materialize


def seed_variant_set(recipe: dict, *, name: str = "Archived set",
                     recipe_id: int | None = None, collection: bool = False,
                     drain: bool = True) -> VariantSet:
    spec = RecipeSpec.model_validate(recipe)
    compiled = compile_recipe(spec, specs=operations.registry_specs())
    base_seed = max(0, spec.seed.value)
    planned, collisions = materialize(compiled, base_seed=base_seed)
    assert not collisions
    snapshot = compiled.snapshot()
    snapshot["seed"]["value"] = base_seed
    stages: list[list[dict]] = [[] for _ in compiled.stages]
    indexes: dict[int, int] = {}
    for index, item in enumerate(planned):
        indexes[index] = len(stages[item.stage])
        stages[item.stage].append({
            "stage": item.stage, "ordinal": item.ordinal, "key": item.key,
            "values_json": store.dumps(item.values), "params_json": store.params_json(item.request),
            "output_name": item.output_name,
            "parent": indexes[item.parent] if item.parent is not None else None,
        })
    row, inserted = store.insert_set(VariantSet(
        name=name, recipe_id=recipe_id, recipe_json=store.dumps(snapshot),
        operation=compiled.stages[0].operation.kind,
        source_asset_ids_json=store.dumps(list(spec.sources)), group_id=f"vset-{uuid.uuid4().hex}",
        expected=len(planned), collection_id=db.create_collection(name).id if collection else None,
        replay_json=store.dumps({"base_seed": base_seed, "seed_mode": spec.seed.mode,
                                "recipe_version": spec.version}),
    ), stages)
    assert inserted and row.id is not None
    if drain:
        asyncio.run(service.reconcile_set(row.id))
    seeded = store.get_set(row.id)
    assert seeded is not None
    return seeded
