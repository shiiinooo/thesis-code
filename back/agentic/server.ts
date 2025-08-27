import { Hono } from "hono";
import { serve } from "@hono/node-server";
import { cors } from "hono/cors";
import { z } from "zod";
import { HumanMessage } from "@langchain/core/messages";

import { graph } from "./langgraph/graph";

const app = new Hono();
app.use("*", cors());

app.get("/health", (c) => c.json({ ok: true }));

const SearchBody = z.object({
  query: z.string().min(1),
});

app.post("/search", async (c) => {
  try {
    const body = await c.req.json();
    const parsed = SearchBody.safeParse(body);
    if (!parsed.success) {
      return c.json({ error: parsed.error.flatten() }, 400);
    }

    const { query } = parsed.data;

    // Run the LangGraph agentic pipeline
    const result = await graph.invoke({ input: new HumanMessage(query) });

    // Expecting graph to produce SearchResult[] in 'output'
    // Normalize to product_ids for Python caller compatibility
    const output = (result as any)?.output ?? [];
    const productIds: number[] = Array.isArray(output)
      ? output
          .map((r: any) => (typeof r?.id === "number" ? r.id : undefined))
          .filter((id: number | undefined) => typeof id === "number")
      : [];

    return c.json({ product_ids: productIds, raw: output });
  } catch (err: any) {
    // Minimal error logging
    console.error("/search error:", String(err?.message ?? err));
    return c.json(
      { error: "internal_error", detail: String(err?.message ?? err) },
      500
    );
  }
});

const PORT = parseInt(process.env.PORT || "3001", 10);
serve({ fetch: app.fetch, port: PORT }, () => {
  console.log(`Server listening on http://localhost:${PORT}`);
});


