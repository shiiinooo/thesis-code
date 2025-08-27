import { tool } from "@langchain/core/tools";
import { z } from "zod";

import { productAttributeRequirementSchema } from "../../types/search";

export const queryAnalysisSchema = z.object({
  tableName: z
    .enum(["products", "companies"] as const)
    .describe("The type of search to perform: products or companies"),
  entityName: z
    .string()
    .describe(
      "The extracted search term (product name or company name) from the query",
    ),
  synonyms: z
    .array(z.string())
    .describe(
      "REQUIRED: Industry-standard synonyms and acronyms for the entityName (e.g., for 'power conditioning unit': ['pcdu', 'pcu', 'power control unit']). This field MUST contain acronyms and alternative names. Use empty array if no synonyms exist.",
    ),
  keywords: z
    .array(z.string())
    .optional()
    .describe(
      'List of basic keywords extracted from entity name words ONLY. NO acronyms or synonyms allowed (e.g., for "power conditioning unit": ["power", "conditioning", "unit"])',
    ),
  location: z
    .string()
    .optional()
    .describe(
      "Extracted location information ilike city, country, or region from the query",
    ),
  justification: z.string().describe("Why this search target was chosen"),
  attributeRequirements: z
    .array(productAttributeRequirementSchema)
    .optional()
    .describe(
      "List of product attribute requirements extracted from the query",
    ),
  // Technical parameters
  component_type: z
    .string()
    .optional()
    .describe("The main product/component type"),
  parameters: z
    .array(
      z.object({
        name: z.string().optional().describe("The name of the parameter"),
        value: z.string().optional().describe("The value of the parameter"),
        unit: z.string().optional().describe("The unit of the parameter"),
        description: z
          .string()
          .optional()
          .describe("The description of the parameter"),
      }),
    )
    .optional()
    .describe("Technical parameters extracted from query"),
  raw_specification: z
    .string()
    .optional()
    .describe("The processed/translated query text"),
});

export const formatResultsTool = tool(
  async (args: any) => {
    const { dbResults } = args || {};
    const parsedDbResults = JSON.parse(dbResults);

    // Get database results, handling error case
    const dbResultsArray = Array.isArray(parsedDbResults)
      ? parsedDbResults
      : parsedDbResults.results || [];

    // Return just the results - we can get count from array.length
    return JSON.stringify(dbResultsArray, null, 2);
  },
  {
    name: "format_results",
    description: "Format database search results (DB-only mode)",
    schema: z.object({
      dbResults: z.string().describe("Results from database search"),
    }),
  },
);
