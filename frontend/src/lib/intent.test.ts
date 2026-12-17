import { describe, expect, it } from "vitest";
import type { SessionState, TurnView } from "../api/types";
import {
  assembleTurn,
  effectiveState,
  emptyComposer,
  emptyState,
  parseComposer,
  refusalSlot,
  retryTurn,
  stateChange,
  type Composer,
} from "./intent";

const composer = (patch: Partial<Composer>): Composer => ({ ...emptyComposer(), ...patch });

// The state the first turn of the captured scenario carries after it.
const carried: SessionState = {
  references: {
    identity: { reference_set: 1, revision: 1 },
    outfit: { reference_set: 2, revision: 1 },
  },
  settings: {},
};

describe("assembleTurn", () => {
  it("generates with a character and outfit bound", () => {
    const request = assembleTurn(
      composer({
        text: "  A woman reading in a sunlit cafe, film photograph ",
        references: {
          identity: { reference_set: 1, revision: 1 },
          outfit: { reference_set: 2, revision: 1 },
        },
      }),
      emptyState(),
    );
    expect(request).toEqual({
      text: "A woman reading in a sunlit cafe, film photograph",
      intent: {
        operation: "generate",
        count: 1,
        keep: [],
        references: {
          identity: { reference_set: 1, revision: 1 },
          outfit: { reference_set: 2, revision: 1 },
        },
      },
      state: { references: {}, settings: {} },
    });
  });

  it("edits one image, carrying the conversation's references without restating them", () => {
    const request = assembleTurn(
      composer({
        text: "make it night",
        mode: "edit",
        target: 41,
        references: { identity: { reference_set: 1, revision: 1 } },
      }),
      carried,
    );
    expect(request.intent).toEqual({ operation: "edit", target: 41, count: 1, keep: [], references: {} });
    expect(request.state).toEqual({ references: {}, settings: {} });
  });

  it("asks for six variations keeping the character and outfit", () => {
    const request = assembleTurn(
      composer({
        text: "Keep the same character and outfit. Give me six more photographs",
        mode: "variations",
        target: 6,
        count: 6,
        keep: ["outfit", "identity"],
      }),
      carried,
    );
    expect(request.intent).toEqual({
      operation: "variations",
      target: 6,
      count: 6,
      keep: ["identity", "outfit"],
      references: {},
    });
  });

  it("sends a new description for variations as intent.prompt, and only for variations", () => {
    const variations = assembleTurn(
      composer({ text: "six more", mode: "variations", target: 6, prompt: " on a beach " }),
      carried,
    );
    expect(variations.intent.prompt).toBe("on a beach");
    const edit = assembleTurn(composer({ text: "x", mode: "edit", target: 6, prompt: "ignored" }), carried);
    expect(edit.intent.prompt).toBeUndefined();
  });

  it("clears a role with null and drops it from keep", () => {
    const request = assembleTurn(
      composer({ mode: "variations", target: 6, keep: ["identity", "outfit"], references: { outfit: null } }),
      carried,
    );
    expect(request.state.references).toEqual({ outfit: null });
    expect(request.intent.keep).toEqual(["identity"]);
  });

  it("replaces a role and never keeps what it replaces", () => {
    const request = assembleTurn(
      composer({
        mode: "variations",
        target: 6,
        keep: ["identity", "outfit"],
        references: { outfit: [77, 78] },
      }),
      carried,
    );
    expect(request.intent.references).toEqual({ outfit: [77, 78] });
    expect(request.intent.keep).toEqual(["identity"]);
  });

  it("does not clear a role nothing carries", () => {
    expect(assembleTurn(composer({ references: { pose: null } }), carried).state.references).toEqual({});
  });

  it("sends only settings that change, and null to clear one", () => {
    const inherited: SessionState = { references: {}, settings: { aspect: "3:4", quality: "High" } };
    const request = assembleTurn(
      composer({ settings: { aspect: "3:4", quality: null, backend: "remote" } }),
      inherited,
    );
    expect(request.state.settings).toEqual({ quality: null, backend: "remote" });
  });

  it("is a generate without a target, whatever the mode says", () => {
    const request = assembleTurn(composer({ text: "x", mode: "variations", keep: ["identity"] }), carried);
    expect(request.intent.operation).toBe("generate");
    expect(request.intent.keep).toEqual([]);
    expect(request.intent.target).toBeUndefined();
  });

  it("preserves a changed selection order and an explicit reset to the saved defaults", () => {
    const before: SessionState = {
      references: { identity: { reference_set: 1, revision: 1, asset_ids: [13, 12] } },
      settings: {},
    };
    const reordered = { reference_set: 1, revision: 1, asset_ids: [12, 13] };
    expect(assembleTurn(composer({ references: { identity: reordered } }), before).intent.references).toEqual(
      { identity: reordered },
    );
    expect(
      assembleTurn(composer({ references: { identity: before.references.identity } }), before).intent
        .references,
    ).toEqual({});
    expect(
      assembleTurn(composer({ references: { identity: { reference_set: 1, revision: 1 } } }), before).intent
        .references,
    ).toEqual({ identity: { reference_set: 1, revision: 1 } });
  });

  it("clamps the count to 1-8", () => {
    expect(assembleTurn(composer({ count: 12 }), carried).intent.count).toBe(8);
    expect(assembleTurn(composer({ count: 0 }), carried).intent.count).toBe(1);
  });

  it("lays the composer's changes over the inherited state", () => {
    const next = effectiveState(
      carried,
      composer({ references: { outfit: null, pose: [9] }, settings: { aspect: "1:1" } }),
    );
    expect(next).toEqual({
      references: { identity: { reference_set: 1, revision: 1 }, pose: [9] },
      settings: { aspect: "1:1" },
    });
  });
});

describe("retryTurn", () => {
  it("repeats a turn as a sibling, pinned to the revisions it recorded", () => {
    const parent: SessionState = {
      references: { identity: { reference_set: 1, revision: 1 } },
      settings: {},
    };
    const turn = {
      text: "in the rain",
      intent: {
        operation: "generate",
        target: null,
        mask: null,
        count: 2,
        keep: [],
        references: { outfit: { reference_set: 2, revision: null } },
        prompt: "",
        notes: "",
      },
      state: {
        references: {
          identity: { reference_set: 1, revision: 1 },
          outfit: { reference_set: 2, revision: 3 },
        },
        settings: { aspect: "3:4" },
      },
    } as unknown as TurnView;
    const request = retryTurn(turn, parent);
    expect(request.text).toBe("in the rain");
    expect(request.intent.references).toEqual({ outfit: { reference_set: 2, revision: 3 } });
    expect(request.state).toEqual({ references: {}, settings: { aspect: "3:4" } });
  });

  it("expresses a cleared role as null", () => {
    expect(
      stateChange(carried, { references: { identity: carried.references.identity! }, settings: {} }),
    ).toEqual({
      references: { outfit: null },
      settings: {},
    });
  });
});

describe("refusalSlot", () => {
  it.each([
    ["intent.references.outfit", "role:outfit"],
    ["state.references.identity", "role:identity"],
    ["intent.references.lighting", "general"],
    ["state.references", "references"],
    ["intent.references", "references"],
    ["state.settings.backend", "setting:backend"],
    ["state.settings.aspect", "setting:aspect"],
    ["intent.target", "target"],
    ["intent.count", "count"],
    ["intent.keep", "keep"],
    ["intent.prompt", "prompt"],
    ["text", "text"],
    ["intent.mask", "general"],
    ["compile", "general"],
    [undefined, "general"],
  ])("puts %s beside %s", (field, slot) => {
    expect(refusalSlot(field)).toBe(slot);
  });
});

describe("parseComposer", () => {
  it("reads back a stored draft and drops what is not one", () => {
    const stored = composer({
      text: "hi",
      mode: "variations",
      target: 3,
      references: { identity: { reference_set: 1 } },
    });
    expect(parseComposer(JSON.parse(JSON.stringify(stored)))).toEqual(stored);
    expect(parseComposer({ text: "x", references: { identity: "bad", pose: [] } })?.references).toEqual({});
    expect(parseComposer(null)).toBeNull();
    expect(parseComposer({ nope: 1 })).toBeNull();
  });
});
