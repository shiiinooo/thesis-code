import { BaseMessage } from "@langchain/core/messages";
import { Annotation, END, START, StateGraph } from "@langchain/langgraph";
import { generateObject } from "ai";

import { modelOpenAIGPT5Mini } from "../lib/llm-providers";
import type { QueryAnalysis, SearchResult } from "../types/search";
import { formatResultsTool, queryAnalysisSchema } from "./tools";

import { dbSearchTool } from "./tools/db-search-tool";
import { db } from "../db/drizzle";
// import { proposedCompanies, proposedProducts, unresolvedQueries } from "../../db/app/schema";

// DB-only search workflow: analyze query → database search → format results

// Define graph state
const StateAnnotation = Annotation.Root({
  input: Annotation<BaseMessage>(),
  queryAnalysis: Annotation<QueryAnalysis>(),
  dbResults: Annotation<string>(),
  output: Annotation<SearchResult[]>(),
});

// 1) Analyze/normalize the user's query into structured params with enriched system prompt
async function analyzeQuery(state: typeof StateAnnotation.State) {
  const t0 = Date.now();
  console.log("[graph] -> analyzeQuery: start");
  const userQuery = state.input.content.toString();

  const systemPrompt = `You are an expert aerospace and technical product analyst with deep knowledge of industry terminology.

**CRITICAL FIELD SEPARATION RULE**: 
- synonyms field = acronyms and alternative names (e.g., "pcdu", "pcu", "rw", "st")
- keywords field = core words from entityName ONLY (e.g., "power", "conditioning", "unit")
- NEVER put acronyms in keywords field, ALWAYS put them in synonyms field

**CRITICAL: Industry Expertise & Typo Correction**

You have comprehensive knowledge of aerospace, electronics, and technical products. If you encounter terms that don't exist in the industry or are obvious typos, you MUST correct them automatically.

**Industry Knowledge:**
- Reaction wheels are spacecraft attitude control devices
- Solar panels/arrays are power generation systems
- Thrusters are propulsion devices
- Magnetometers are magnetic field sensors
- Gyroscopes measure angular velocity
- Star trackers determine spacecraft orientation

**Step 1: Translation and Technical Parameter Extraction**

If the user query is not in English, translate it to English following these rules:

1. ALWAYS translate technical terms and product types to their standard English equivalents:
   - "carte électronique" -> "electronic card"
   - "capteur" -> "sensor"
   - "ordinateur de bord" -> "onboard computer"

2. Keep company names and locations in their original form unless they have well-known
   English translations (e.g., "München" -> "Munich", "París" -> "Paris")

3. **APPLY TYPO CORRECTION**: If you detect obvious typos or non-existent technical terms, correct them to the proper industry standard terms.

Extract technical parameters from the (translated and corrected) query:
- "component_type": The main product/component type (after typo correction)
- "parameters": Array of specific technical parameters mentioned
- "raw_specification": The corrected query text (not the original with typos)

**Step 2: Search Analysis**

Based on the extracted and corrected technical parameters, determine search parameters:

**Determine Search Target (tableName):**
- If the query explicitly asks for companies, manufacturers, suppliers, vendors, or lists company names, set tableName to 'companies'
- Otherwise, set tableName to 'products'

**Extract Search Information:**

**If tableName is 'products':**
- entityName: Use ONLY the corrected core product type from 'component_type' (e.g., "reaction wheel", "solar panels"). Do NOT include technical specifications, dimensions, or interface details in entityName.
- synonyms: **REQUIRED** - Generate industry-standard synonyms and acronyms for the entityName. These will be searched alongside entityName with OR logic:
  - "power conditioning unit" → ["pcdu", "pcu", "power control unit"]
  - "reaction wheel" → ["rw", "momentum wheel"]  
  - "solar panel" → ["solar array", "photovoltaic", "pv"]
  - "star tracker" → ["st", "attitude sensor"]
  - "magnetometer" → ["mag", "magnetic sensor"]
  - "gyroscope" → ["gyro", "angular rate sensor"]
  - "thruster" → ["propulsion", "engine"]
  - "antenna" → ["rf", "communication"]
  - "transponder" → ["transceiver", "beacon"]
  - "flight computer" → ["obc", "onboard computer"]
  - "power supply" → ["psu", "power converter"]
  - "battery" → ["energy storage", "cells"]
  - "inverter" → ["dc-ac converter"]
  - "regulator" → ["voltage regulator", "buck converter"]
  - If no synonyms exist for a term, use an empty array []
- keywords: Generate basic search keywords by splitting the corrected entityName into words, convert to lowercase, and singularize words longer than 3 characters ending in 's' (e.g., "panels" -> "panel"). **DO NOT include synonyms or acronyms in keywords**
- location: Extract from query if mentioned
- attributeRequirements: DO NOT populate this field - leave it empty. The LLM-based attribute extraction in the database search will handle this using the 'parameters' array.

**If tableName is 'companies':**
- entityName: Consider the corrected component_type if relevant (e.g., "manufacturers of [component_type]")
- keywords: Extract key components for company searches
- location: Extract from query if mentioned

- **General Rules:**
- justification: Briefly explain your analysis choices and any corrections made
- DO NOT add generic terms unless they're part of specific requirements
- ONLY include what was explicitly mentioned or clearly implied (after correction)
- NEVER set fields to null - omit optional fields if not present
- Prioritize clear product searches unless company-specific language is present
- **CRITICAL SEPARATION**: 
  - synonyms field MUST contain acronyms and alternative names (e.g., "pcdu", "pcu")
  - keywords field MUST contain ONLY core words from entityName (e.g., "power", "conditioning", "unit")
  - NEVER put acronyms like "pcdu", "pcu", "rw", "st" in keywords field
  - ALWAYS put acronyms in synonyms field

Examples:

1. Query: "reaction wheel 40mN RS485 44.8mm 67mm"
Expected output:
{
  "tableName": "products",
  "entityName": "reaction wheel",
  "synonyms": ["rw", "momentum wheel"],
  "keywords": ["reaction", "wheel"],
  "justification": "Product search for reaction wheel with technical specifications extracted separately",
  "component_type": "reaction wheel",
  "parameters": [
    {"name": "torque", "value": "40", "unit": "mN", "description": "Torque specification"},
    {"name": "interface", "value": "RS485", "description": "Communication interface"},
    {"name": "dimension", "value": "44.8", "unit": "mm", "description": "Dimension specification"},
    {"name": "dimension", "value": "67", "unit": "mm", "description": "Dimension specification"}
  ],
  "raw_specification": "reaction wheel 40mN RS485 44.8mm 67mm"
}

2. Query: "power conditioning unit 12V"
Expected output:
{
  "tableName": "products",
  "entityName": "power conditioning unit",
  "synonyms": ["pcdu", "pcu", "power control unit"],
  "keywords": ["power", "conditioning", "unit"],
  "justification": "Product search for power conditioning unit with voltage specification. Synonyms include common acronyms for comprehensive coverage.",
  "component_type": "power conditioning unit",
  "parameters": [
    {"name": "voltage", "value": "12", "unit": "V", "description": "Voltage specification"}
  ],
  "raw_specification": "power conditioning unit 12V"
}`;

  const { object } = await generateObject({
    model: modelOpenAIGPT5Mini,
    schema: queryAnalysisSchema as unknown as any,
    prompt: userQuery,
    system: systemPrompt,
  });

  // Normalize fields to ensure downstream tools always receive valid inputs
  const normalized = {
    ...object,
    entityName: (object as any)?.entityName || "",
    synonyms: Array.isArray((object as any)?.synonyms)
      ? (object as any).synonyms
      : [],
    keywords: Array.isArray((object as any)?.keywords)
      ? (object as any).keywords
      : [],
  } as any;

  console.log("[graph] <- analyzeQuery: done", { ms: Date.now() - t0, table: normalized.tableName, entity: normalized.entityName });
  return { queryAnalysis: normalized };
}

// 2) Execute DB search using the structured params
async function executeDatabaseSearch(state: typeof StateAnnotation.State) {
  const t0 = Date.now();
  console.log("[graph] -> executeDatabaseSearch: start");
  const analysis = state.queryAnalysis;
  // Prefer model-like tokens (e.g., "cmg-12", "cmg 15-45s") from the raw query when present
  const rawText = (analysis.raw_specification || state.input.content.toString() || "").toString();
  const modelTokenRegexes = [
    /(cmg[\s-]?\d+(?:-\d+[a-z]?)?)/i, // CMG patterns
    /([a-z]*\d[\w-]*\d[a-z]?)/i,      // alnum-hyphen tokens with digits
  ];
  let modelToken: string | undefined;
  for (const rx of modelTokenRegexes) {
    const m = rawText.match(rx);
    if (m && m[1]) { modelToken = m[1].trim(); break; }
  }
  // Enhanced search term extraction
  let searchTermForDb = (modelToken || analysis.entityName || "").toString();
  
  // If we have a model token, use it directly
  if (modelToken) {
    searchTermForDb = modelToken;
  } else if (analysis.entityName) {
    // For entity names, try to extract the most specific part
    const entityParts = analysis.entityName.split(' ');
    if (entityParts.length > 1) {
      // For multi-word entities, try the last part first (often more specific)
      searchTermForDb = entityParts[entityParts.length - 1];
    } else {
      searchTermForDb = analysis.entityName;
    }
  }
  
  // Fallback to original query if still empty
  if (!searchTermForDb) {
    searchTermForDb = state.input.content.toString().replace(/^find\s+/i, '').trim();
  }
  const results = await dbSearchTool.invoke({
    tableName: analysis.tableName,
    searchTerm: searchTermForDb,
    synonyms: analysis.synonyms,
    location: analysis.location,
    attributeRequirements: analysis.attributeRequirements,
    keywords: analysis.keywords,
    userQuery: analysis.raw_specification || state.input.content.toString(),
  });
  console.log("[graph] <- executeDatabaseSearch: done", { ms: Date.now() - t0, count: Array.isArray(results) ? results.length : 0 });
  return { dbResults: JSON.stringify(results) };
}

// 3) Format results
async function formatResults(state: typeof StateAnnotation.State) {
  const t0 = Date.now();
  console.log("[graph] -> formatResults: start");
  const formatted = await formatResultsTool.invoke({
    dbResults: state.dbResults || "[]",
  });
  const output = JSON.parse(formatted);
  console.log("[graph] <- formatResults: done", { ms: Date.now() - t0, count: Array.isArray(output) ? output.length : 0 });
  return { output };
}

// Compile the graph
const workflow = new StateGraph(StateAnnotation)
  .addNode("analyzeQuery", analyzeQuery)
  .addNode("executeDatabaseSearch", executeDatabaseSearch)
  .addNode("formatResults", formatResults)
  .addEdge(START, "analyzeQuery")
  .addEdge("analyzeQuery", "executeDatabaseSearch")
  .addEdge("executeDatabaseSearch", "formatResults")
  .addEdge("formatResults", END);

export const graph = workflow.compile();


