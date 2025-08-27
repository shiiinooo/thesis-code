import { and, eq, exists, ilike, inArray, or, sql, SQL } from "drizzle-orm";

import { convertUnit, createRegionFilter, createSearchPattern } from "../../utils";
import { tool } from "@langchain/core/tools";
import { generateObject } from "ai";
import { z } from "zod";

import type {
  FullCompany,
  FullProduct,
  ProductAttributeRequirement,
  ProductAttributeValue,
  ProductSearchResult,
  SearchParams,
} from "../../types/search";
import { productAttributeRequirementSchema } from "../../types/search";
import { modelOpenAIGPT5Mini } from "../../lib/llm-providers";

import { db as dbExternal } from "../../db/drizzle";
import {
  companies,
  companyTags,
  companyToTags,
  productAttributes,
  products,
  productTags,
  productToTags,
  productValues,
} from "../../db/schema";

// Toggle verbose internal logging
const DEBUG = false;

// Use proper database types
type ProductSchemaType = FullProduct;
type CompanySchemaType = FullCompany;

// Type for the joined result of productValues with productAttributes
// This represents what we get from the database query that joins these tables
type DatabaseAttributeValue = {
  componentId: number | null;
  attributeKey: string | null;
  numericValue: string | null;
  textValue: string | null;
  unit: string | null;
  attributeId: number | null;
};

// Schema for LLM attribute key selection
const attributeKeySelectionSchema = z.object({
  relevantAttributeKeys: z
    .array(z.string())
    .describe("List of attribute keys that are relevant to the user query"),
  confidence: z
    .number()
    .min(0)
    .max(100)
    .describe("Confidence level in the attribute selection (0-100)"),
  reasoning: z
    .string()
    .describe("Brief explanation of why these attributes were selected"),
});

// Schema for LLM attribute value extraction
const attributeValueExtractionSchema = z.object({
  key: z
    .string()
    .describe("The attribute key for which the value is being extracted."),
  textValue: z
    .string()
    .optional()
    .describe(
      "Extracted text value. Use for non-numeric attributes like 'interface type'.",
    ),
  numericValue: z
    .number()
    .optional()
    .describe(
      "Extracted numeric value. Use for attributes like 'height', 'speed'.",
    ),
  minValue: z
    .number()
    .optional()
    .describe(
      "Minimum value for range comparisons like 'greater than X' or 'at least X'.",
    ),
  maxValue: z
    .number()
    .optional()
    .describe(
      "Maximum value for range comparisons like 'less than X' or 'maximum X'.",
    ),
  unit: z
    .string()
    .optional()
    .describe(
      "The unit associated with the numeric value (e.g., 'mm', 'RPM').",
    ),
});

// Helper function to extract attribute values with LLM
async function extractAttributeValuesWithLLM(
  originalQuery: string,
  attributeKeys: string[],
): Promise<ProductAttributeRequirement[]> {
  if (attributeKeys.length === 0) {
    if (DEBUG) {
      console.log(
        "[LLM Value Extraction] No attribute keys provided, returning empty array.",
      );
    }
    return [];
  }

  if (DEBUG) {
    console.log(
      `[LLM Value Extraction] Extracting values for keys: ${attributeKeys.join(", ")}`,
    );
    console.log(`[LLM Value Extraction] From query: "${originalQuery}"`);
  }

  try {
    const extractionSchema = z.object({
      attributes: z
        .array(attributeValueExtractionSchema)
        .describe(
          "An array of attributes with their extracted values from the query.",
        ),
    });
    const { object: extractedResult } = await generateObject({
      model: modelOpenAIGPT5Mini,
      schema: extractionSchema as unknown as any,
      prompt: `Given the user query below, extract the specific values for the provided list of attribute keys.

User Query: "${originalQuery}"

Attribute Keys to find values for:
${attributeKeys.map((key) => `• ${key}`).join("\n")}

INSTRUCTIONS:
1. For each key, find the corresponding value in the user query.
2. Pay special attention to comparison operators and range expressions:
   - "greater than 64g" or ">64g" → minValue: 64, unit: "g"
   - "less than 100mm" or "<100mm" → maxValue: 100, unit: "mm"
   - "at least 50W" → minValue: 50, unit: "W"
   - "maximum 200RPM" → maxValue: 200, unit: "RPM"
   - "exactly 92mm" or "92mm" (without comparison) → numericValue: 92, unit: "mm"
   - "between 10 and 20kg" → minValue: 10, maxValue: 20, unit: "kg"

3. If a key has a text value, extract the string. For example, for "RS485", the value is "RS485".
4. If an attribute key from the list is NOT mentioned in the query or you cannot find a clear value, do not include it in your response.
5. Only return objects for keys where you can find a clear value in the query.

Examples:
Query: "reaction wheel 4.0Nm-s 6000RPM RS485 height 92mm"
Keys: ["angular momentum", "angular speed", "data interface", "height"]
Expected Output:
[
  { "key": "angular momentum", "numericValue": 4.0, "unit": "Nm-s" },
  { "key": "angular speed", "numericValue": 6000, "unit": "RPM" },
  { "key": "data interface", "textValue": "RS485" },
  { "key": "height", "numericValue": 92, "unit": "mm" }
]

Query: "solar panels with mass greater than 64g and voltage less than 12V"
Keys: ["mass", "voltage"]
Expected Output:
[
  { "key": "mass", "minValue": 64, "unit": "g" },
  { "key": "voltage", "maxValue": 12, "unit": "V" }
]

Query: "power supply between 100W and 200W"
Keys: ["power"]
Expected Output:
[
  { "key": "power", "minValue": 100, "maxValue": 200, "unit": "W" }
]
`,
      system: `You are an AI assistant specialized in extracting structured data from technical user queries.

Your primary task is to correctly identify comparison operators and range expressions:

**Comparison Keywords:**
- Greater than, more than, above, over, at least, minimum, min → use minValue
- Less than, below, under, maximum, max, up to → use maxValue
- Exactly, equal to, or no comparison operator → use numericValue
- Between X and Y → use both minValue and maxValue

**Critical Rule:** When users specify ranges or comparisons (>, <, ≥, ≤), you MUST use minValue/maxValue appropriately. Do NOT use numericValue for comparisons.`,
    });

    if (DEBUG) {
      console.log(
        `[LLM Value Extraction] Successfully extracted ${extractedResult.attributes.length} attribute values.`,
      );
      console.log(
        "[LLM Value Extraction] Extracted attributes:",
        JSON.stringify(extractedResult.attributes, null, 2),
      );
    }

    return extractedResult.attributes;
  } catch (error) {
    console.error(`[LLM Value Extraction] Error during value extraction:`, error);
    return [];
  }
}

// Helper function to extract the attributes from products
async function selectRelevantAttributeKeysWithLLM(
  originalQuery: string,
  availableAttributeKeys: string[],
): Promise<string[]> {
  if (DEBUG) {
    console.log(
      `[LLM Attribute Key Selection] Analyzing query: "${originalQuery}"`,
    );
    console.log(
      `[LLM Attribute Key Selection] Available attribute keys count: ${availableAttributeKeys.length}`,
    );
  }

  if (availableAttributeKeys.length === 0) {
    console.log(
      "[LLM Attribute Key Selection] No attribute keys available, returning empty array",
    );
    return [];
  }

  try {
    const { object: selection } = await generateObject({
      model: modelOpenAIGPT5Mini,
      schema: attributeKeySelectionSchema as unknown as any,
      prompt: `User query: "${originalQuery}"

Available attribute keys:
${availableAttributeKeys.map((key) => `• ${key}`).join("\n")}

Analyze the user's query and return ONLY the attribute keys that are directly relevant for filtering products based on this query.

Look for:
- Technical specifications mentioned in the query (speed, power, voltage, etc.)
- Physical characteristics (dimensions, weight, size)
- Interface/connectivity requirements (RS485, USB, etc.)
- Performance metrics (torque, capacity, frequency, etc.)
- Operating conditions (temperature, environment, etc.)

Return only the attribute keys that match requirements found in the user query.`,

      system: `You are an expert at matching user requirements to technical product attributes.

Your task is to analyze a user query and identify which attribute keys from a given list are relevant for filtering products.

SELECTION RULES:

1. **Direct Relevance Only:**
   - Only select attribute keys that directly relate to specifications mentioned in the query
   - If the query mentions "4.0Nm-s", look for torque/momentum related attributes
   - If the query mentions "6000RPM", look for speed/rotation related attributes
   - If the query mentions "RS485", look for interface/communication related attributes
   - If the query mentions dimensions like "197mm", look for size/dimension attributes

2. **Common Attribute Patterns:**
   - Speed/RPM: "angular speed", "rotation speed", "max speed", "rpm"
   - Torque: "torque", "momentum", "angular momentum", "holding torque"
   - Interfaces: "data interface", "communication", "protocol", "interface"
   - Dimensions: "length", "width", "height", "diameter", "size"
   - Power: "voltage", "current", "power consumption", "power"
   - Temperature: "operating temperature", "temperature range"

3. **Quality Guidelines:**
   - Be conservative - only include attributes you're confident about
   - Don't include generic attributes unless specifically relevant
   - Focus on attributes that could actually filter the search results
   - Ignore attributes that are too vague or unrelated

4. **Choose the Best Fit (CRITICAL):**
   - If a single requirement from the query (e.g., "6000RPM") could plausibly match multiple attribute keys (e.g., "angular speed", "maximum rotation rate"), you MUST select ONLY ONE.
   - Choose the key that is the most specific or common term for that requirement. For instance, 'maximum rotation rate' is generally more descriptive than a generic 'angular speed' when a specific RPM is given.
   - This prevents creating redundant filters for the same user requirement.

5. **Examples:**
   - Query: "reaction wheel 4.0Nm-s 6000RPM RS485 197mm"
     → Select: "angular momentum", "maximum rotation rate", "data interface", "length" (if these keys exist and are the best fit)
   - Query: "5V power supply 2A"
     → Select: "voltage", "current", "power" (if these keys exist)

Return only the exact attribute key strings from the provided list.`,
    });

    if (DEBUG) {
      console.log(`[LLM Attribute Key Selection] LLM Selection Results:`);
      console.log(
        `- Selected ${selection.relevantAttributeKeys.length} attribute keys`,
      );
      console.log(`- Confidence: ${selection.confidence}`);
      console.log(`- Reasoning: ${selection.reasoning}`);
      console.log(
        `- Selected keys: ${selection.relevantAttributeKeys.join(", ")}`,
      );
    }

    return selection.relevantAttributeKeys;
  } catch (error) {
    console.error(
      `[LLM Attribute Key Selection] Error in attribute key selection:`,
      error,
    );
    if (DEBUG) console.log("[LLM Attribute Key Selection] Falling back to empty array");
    return [];
  }
}

// HELPER FUNCTIONS FOR PRODUCT SEARCH
// Helper function to build base WHERE conditions for product name and company location
function buildBaseWhereConditions(
  searchTerm: string | undefined,
  location: string | undefined,
  hasActualLocation: boolean,
  flexMatchKeywords: string[] | undefined,
  synonyms: string[] | undefined,
): SQL[] {
  const conditions: SQL[] = [];
  if (searchTerm) {
    // Simplified: behave like test generation SQL: name ILIKE '%searchTerm%'
    const nameCond = ilike(products.name, `%${searchTerm}%`);
    // Minimal tag fallback: also allow a tag match for the same token
    const tagCond = exists(
      dbExternal
        .select()
        .from(productToTags)
        .innerJoin(productTags, eq(productToTags.tagId, productTags.id))
        .where(
          and(
            eq(productToTags.productId, products.id),
            ilike(productTags.name, `%${searchTerm}%`),
          ),
        ),
    );
    const orNameOrTag = or(nameCond, tagCond as unknown as SQL);
    if (orNameOrTag) {
      conditions.push(orNameOrTag as unknown as SQL);
    }
  }

  // Support keyword and tag matching even when searchTerm is missing
  if (!searchTerm && flexMatchKeywords && flexMatchKeywords.length > 0) {
    const individualWordSqlConditions = flexMatchKeywords.map((keyword) =>
      ilike(products.name, `%${keyword}%`),
    );

    if (individualWordSqlConditions.length > 0) {
      const andedWordSql =
        individualWordSqlConditions.length === 1
          ? individualWordSqlConditions[0]
          : and(...individualWordSqlConditions);
      if (andedWordSql) {
        conditions.push(andedWordSql);
      }
    }

    // Also search in product tags for keywords
    const tagSearchConditions = flexMatchKeywords.map((keyword) => {
      return exists(
        dbExternal
          .select()
          .from(productToTags)
          .innerJoin(productTags, eq(productToTags.tagId, productTags.id))
          .where(
            and(
              eq(productToTags.productId, products.id),
              ilike(productTags.name, `%${keyword}%`)
            )
          )
      );
    });
    if (tagSearchConditions.length > 0) {
      const tagCondition = or(...tagSearchConditions);
      if (tagCondition) {
        conditions.push(tagCondition);
      }
    }
  }

  // Enhanced synonym handling
  if (synonyms && synonyms.length > 0) {
    // Add synonym matching to name conditions
    const synonymNameConditions = synonyms.map((synonym) =>
      ilike(products.name, `%${synonym}%`)
    );
    
    // Add synonym tag matching
    const synonymTagConditions = synonyms.map((synonym) => {
      return exists(
        dbExternal
          .select()
          .from(productToTags)
          .innerJoin(productTags, eq(productToTags.tagId, productTags.id))
          .where(
            and(
              eq(productToTags.productId, products.id),
              ilike(productTags.name, `%${synonym}%`)
            )
          )
      );
    });
    
    // Combine all synonym conditions
    const allSynonymConditions = [...synonymNameConditions, ...synonymTagConditions];
    if (allSynonymConditions.length > 0) {
      const synonymCondition = or(...allSynonymConditions);
      if (synonymCondition) {
        conditions.push(synonymCondition);
      }
    }
  }
  if (hasActualLocation && location) {
    const locationConditions: (SQL | undefined)[] = [];

    // SQL: companies.country ILIKE '%location%'
    locationConditions.push(ilike(companies.country, `%${location}%`));

    // SQL: companies.city ILIKE '%location%'
    locationConditions.push(ilike(companies.city, `%${location}%`));

    // Use the proper region filter utility instead of direct casting
    const regionFilter = createRegionFilter(location);
    if (regionFilter) {
      locationConditions.push(regionFilter);
    }

    const validLocationConditions = locationConditions.filter((c): c is SQL => !!c);
    if (validLocationConditions.length > 0) {
      const locationCondition = or(...validLocationConditions);
      if (locationCondition) {
        conditions.push(locationCondition);
      }
    }
  }
  return conditions;
}

// Helper function to build the attribute filter SQL condition (subquery)
// Takes pre-filtered product IDs to limit the search scope
async function buildAttributeFilterCondition(
  attributeRequirements: ProductAttributeRequirement[] | undefined,
  preFilteredProductIds: number[] | undefined, // New parameter for already filtered IDs
): Promise<SQL | undefined> {
  if (!attributeRequirements || attributeRequirements.length === 0) {
    return undefined;
  }

  // If the caller explicitly passed an empty list, nothing can match
  if (preFilteredProductIds && preFilteredProductIds.length === 0) {
    return eq(products.id, -1);
  }

  // Fetch product names for logging purposes
  let productNamesById: Record<number, string> = {};
  if (preFilteredProductIds && preFilteredProductIds.length > 0) {
    const productDetailsForLogging = await dbExternal
      .select({ id: products.id, name: products.name })
      .from(products)
      .where(inArray(products.id, preFilteredProductIds));

    productNamesById = productDetailsForLogging.reduce(
      (acc, p) => {
        acc[p.id] = p.name ?? "Unknown";
        return acc;
      },
      {} as Record<number, string>,
    );
  }

  // First, get all relevant product values with their units from the database
  const relevantAttributes = attributeRequirements.map((req) => req.key);

  // Build the query conditions
  const whereConditions: SQL[] = [];

  // Filter by attribute keys using a case-insensitive exact match
  if (relevantAttributes.length > 0) {
    const attributeKeyCondition = or(
      ...relevantAttributes.map((key) => ilike(productAttributes.key, key)),
    );
    if (attributeKeyCondition) {
      whereConditions.push(attributeKeyCondition);
    }
  }

  // If pre-filtered product IDs are provided, only search within those IDs
  if (preFilteredProductIds && preFilteredProductIds.length > 0) {
    whereConditions.push(
      inArray(productValues.componentId, preFilteredProductIds),
    );
  }

  // Query to get all product values that match the attribute keys we're interested in
  const allRelevantValues = await dbExternal
    .select({
      componentId: productValues.componentId,
      attributeKey: productAttributes.key,
      numericValue: productValues.numericValue,
      textValue: productValues.textValue,
      unit: productValues.unit,
      attributeId: productValues.attributeId,
    })
    .from(productValues)
    .leftJoin(
      productAttributes,
      eq(productValues.attributeId, productAttributes.id),
    )
    .where(and(...whereConditions));

  // A product must satisfy ALL requirements.
  const finalMatchingIds = new Set<number>();

  // Group all attribute values by product ID for easier lookup
  const valuesByProductId: Record<number, DatabaseAttributeValue[]> = {};
  for (const v of allRelevantValues) {
    if (!v.componentId) continue;
    if (!valuesByProductId[v.componentId]) {
      valuesByProductId[v.componentId] = [];
    }
    valuesByProductId[v.componentId].push(v);
  }

  // Determine candidate products to evaluate: use preFilteredProductIds when provided,
  // otherwise consider all products that have at least one relevant attribute key
  const candidateProductIds: number[] = preFilteredProductIds && preFilteredProductIds.length > 0
    ? preFilteredProductIds
    : Object.keys(valuesByProductId).map((k) => parseInt(k, 10)).filter((n) => !isNaN(n));

  // Iterate over each product and check if it satisfies all requirements
  for (const productId of candidateProductIds) {
    let productSatisfiesAllReqs = true;

    for (const req of attributeRequirements) {
      const productValuesForReq = (valuesByProductId[productId] || []).filter(
        (v) =>
          v.attributeKey &&
          v.attributeKey.trim().toLowerCase() === req.key.trim().toLowerCase(),
      );

      // If the product has no attribute for this requirement, it fails.
      if (productValuesForReq.length === 0) {
        productSatisfiesAllReqs = false;
        if (DEBUG) {
          console.log(
            `[ATTR_NOMATCH] Product ID ${productId} failed req '${req.key}': No such attribute key found for this product.`,
          );
        }
        break; // No need to check other requirements for this product
      }

      // Check if any of the product's values for this attribute match the requirement.
      let satisfiesThisReq = false;
      for (const dbValue of productValuesForReq) {
        let matches = true;
        const logDetails: string[] = [];

        // Text value match
        if (req.textValue !== undefined) {
          if (
            !dbValue.textValue ||
            dbValue.textValue.trim().toLowerCase() !==
              req.textValue.trim().toLowerCase()
          ) {
            matches = false;
            logDetails.push(
              `Text mismatch: req='${req.textValue}', db='${dbValue.textValue}'`,
            );
          }
        }

        // Numeric value match
        if (
          matches &&
          (req.numericValue !== undefined ||
            req.minValue !== undefined ||
            req.maxValue !== undefined)
        ) {
          if (
            dbValue.numericValue === undefined ||
            dbValue.numericValue === null
          ) {
            matches = false;
            logDetails.push(`DB has no numeric value`);
          } else {
            // Convert DB value to number more robustly
            let dbNumericValue: number;
            if (typeof dbValue.numericValue === "string") {
              dbNumericValue = parseFloat(dbValue.numericValue);
              if (isNaN(dbNumericValue)) {
                matches = false;
                logDetails.push(
                  `DB value "${dbValue.numericValue}" is not a valid number`,
                );
              }
            } else {
              dbNumericValue = dbValue.numericValue;
            }

            if (matches) {
              let convertedDbValue = dbNumericValue;

              // Handle unit conversion
              if (req.unit && dbValue.unit) {
                // Normalize units for comparison (case-insensitive, trim whitespace, handle synonyms)
                const normalize = (u: string) =>
                  u
                    .toLowerCase()
                    .replace(/·/g, "")
                    .replace(/[\s-]/g, "")
                    .replace(/^n$/, "nms");
                const reqUnitNormalized = normalize(req.unit);
                const dbUnitNormalized = normalize(dbValue.unit);

                if (reqUnitNormalized !== dbUnitNormalized) {
                  // Try unit conversion as a fallback
                  const converted = await convertUnit(
                    dbNumericValue,
                    dbValue.unit,
                    req.unit,
                  );
                  if (converted !== null && !isNaN(converted)) {
                    convertedDbValue = converted;
                    logDetails.push(
                      `Unit converted: ${dbNumericValue} ${dbValue.unit} -> ${convertedDbValue} ${req.unit}`,
                    );
                  } else {
                    matches = false;
                    logDetails.push(
                      `Unit conversion failed: ${dbValue.unit} -> ${req.unit}`,
                    );
                  }
                } else {
                  logDetails.push(
                    `Units match after normalization: req='${req.unit}', db='${dbValue.unit}'`,
                  );
                }
              } else if (req.unit && !dbValue.unit) {
                matches = false;
                logDetails.push(
                  `Requirement has unit "${req.unit}" but DB value has no unit`,
                );
              }

              // Perform value comparisons with appropriate tolerance
              if (matches) {
                // Ensure we have valid numeric values before comparison
                if (isNaN(convertedDbValue)) {
                  matches = false;
                  logDetails.push(
                    `Invalid converted value: ${convertedDbValue}`,
                  );
                } else {
                  const tolerance = Math.max(
                    0.001,
                    Math.abs(convertedDbValue) * 0.001,
                  ); // Use relative tolerance

                  if (req.numericValue !== undefined) {
                    const diff = Math.abs(convertedDbValue - req.numericValue);
                    if (diff > tolerance) {
                      matches = false;
                      logDetails.push(
                        `Value mismatch: req=${req.numericValue}, db=${convertedDbValue}, diff=${diff}, tolerance=${tolerance}`,
                      );
                    } else {
                      logDetails.push(
                        `Value match: req=${req.numericValue}, db=${convertedDbValue}, diff=${diff}`,
                      );
                    }
                  }

                  if (
                    matches &&
                    req.minValue !== undefined &&
                    convertedDbValue < req.minValue
                  ) {
                    matches = false;
                    logDetails.push(
                      `Below minimum: db=${convertedDbValue}, min=${req.minValue}`,
                    );
                  }

                  if (
                    matches &&
                    req.maxValue !== undefined &&
                    convertedDbValue > req.maxValue
                  ) {
                    matches = false;
                    logDetails.push(
                      `Above maximum: db=${convertedDbValue}, max=${req.maxValue}`,
                    );
                  }
                }
              }
            }
          }
        }

        // Enhanced logging
        if (matches) {
          if (DEBUG) {
            console.log(
              `[ATTR_MATCH] Product ID ${productId} satisfied req '${req.key}' with DB value:`,
              JSON.stringify(dbValue),
              logDetails.length > 0 ? `Details: ${logDetails.join(", ")}` : "",
            );
          }
          satisfiesThisReq = true;
          break;
        } else {
          if (DEBUG) {
            console.log(
              `[ATTR_NOMATCH_DETAIL] Product ID ${productId} failed req '${req.key}' with DB value:`,
              JSON.stringify(dbValue),
              `Reasons: ${logDetails.join(", ")}`,
            );
          }
        }
      }

      if (!satisfiesThisReq) {
        productSatisfiesAllReqs = false;
        if (DEBUG) {
          console.log(
            `[ATTR_NOMATCH] Product ID ${productId} failed req '${req.key}': No matching value found.`,
          );
        }
        break; // No need to check other requirements for this product
      }
    }

    if (productSatisfiesAllReqs) {
      finalMatchingIds.add(productId);
    }
  }

  if (DEBUG) {
    console.log(
      `[ATTR FILTER] After all requirements, ${finalMatchingIds.size} products remain.`,
    );
    if (finalMatchingIds && finalMatchingIds.size > 0) {
      const remainingProductNames = [...finalMatchingIds].map(
        (id) => `- ${productNamesById[id]} (ID: ${id})`,
      );
      console.log(
        `[ATTR FILTER] Final products:\n${remainingProductNames.join("\n")}`,
      );
    } else {
      console.log(`[ATTR FILTER] No products remaining.`);
    }
  }

  // If no products matched all requirements, return a condition that finds nothing
  if (finalMatchingIds.size === 0) {
    return eq(products.id, -1);
  }

  // Return SQL condition to match these product IDs
  return inArray(products.id, Array.from(finalMatchingIds));
}

// Helper function to fetch product IDs based on combined conditions
async function fetchFilteredProductIds(
  baseConditions: SQL[],
  attributeCondition: SQL | undefined,
  limit: number = 20, // Add default limit
): Promise<number[]> {
  const allConditions = [...baseConditions];
  if (attributeCondition) {
    allConditions.push(attributeCondition);
  }

  // SQL: SELECT DISTINCT products.id AS id FROM products LEFT JOIN companies ON products.company_id = companies.id
  const baseProductIdsQuery = dbExternal
    .selectDistinct({ id: products.id })
    .from(products)
    .leftJoin(companies, eq(products.companyId, companies.id));

  const productIdsQuery =
    allConditions.length > 0
      ? baseProductIdsQuery.where(and(...allConditions.filter((c): c is SQL => !!c)))
      : baseProductIdsQuery;

  // Add limit to prevent excessive results
  const limitedQuery = productIdsQuery.limit(limit);

  const finalSql = limitedQuery.toSQL();
  if (DEBUG) {
    console.log(
      "Executing Product ID Filter SQL:",
      finalSql.sql,
      "with params:",
      finalSql.params,
      "limit:",
      limit,
    );
  }
  const matchingProductIdsResult = await limitedQuery;
  return matchingProductIdsResult.map((p) => p.id);
}

// Helper function to fetch full product details for given IDs
async function fetchProductDetailsByIds(
  productIds: number[],
): Promise<ProductSchemaType[]> {
  if (productIds.length === 0) return [];
  // SQL: SELECT * FROM products WHERE products.id IN (...)
  const queryBuilder = dbExternal
    .select()
    .from(products)
    .where(inArray(products.id, productIds));

  const finalSql = queryBuilder.toSQL();
  if (DEBUG) {
    console.log(
      "Executing Fetch Product Details SQL:",
      finalSql.sql,
      "with params:",
      finalSql.params,
    );
  }
  return queryBuilder;
}

// Helper function to fetch company data for products and map by ID
async function fetchCompanyDataForProducts(
  productDetailsList: ProductSchemaType[],
): Promise<Record<number, CompanySchemaType>> {
  const companyIds = productDetailsList
    .map((product) => product.companyId)
    .filter((id): id is number => id !== null && id !== undefined);

  if (companyIds.length === 0) return {};

  // SQL: SELECT * FROM companies WHERE companies.id IN (...)
  const queryBuilder = dbExternal
    .select()
    .from(companies)
    .where(inArray(companies.id, [...new Set(companyIds)])); // Use Set to ensure unique IDs

  const finalSql = queryBuilder.toSQL();
  if (DEBUG) {
    console.log(
      "Executing Fetch Company Data for Products SQL:",
      finalSql.sql,
      "with params:",
      finalSql.params,
    );
  }
  const companiesData = await queryBuilder;

  return companiesData.reduce(
    (acc, company) => {
      acc[company.id] = company;
      return acc;
    },
    {} as Record<number, CompanySchemaType>,
  );
}

// Helper function to fetch attributes for product IDs and map by product ID
async function fetchAttributesForProductIds(
  productIds: number[],
): Promise<Record<number, ProductAttributeValue[]>> {
  if (productIds.length === 0) return {};

  // SQL: SELECT product_values.component_id AS productId, product_attributes.key AS key, ...
  //      FROM product_values LEFT JOIN product_attributes ON ... WHERE product_values.component_id IN (...)
  const queryBuilder = dbExternal
    .select({
      productId: productValues.componentId,
      key: productAttributes.key,
      textValue: productValues.textValue,
      numericValue: productValues.numericValue,
      unit: productValues.unit,
    })
    .from(productValues)
    .leftJoin(
      productAttributes,
      eq(productValues.attributeId, productAttributes.id),
    )
    .where(inArray(productValues.componentId, productIds));

  const finalSql = queryBuilder.toSQL();
  if (DEBUG) {
    console.log(
      "Executing Fetch Product Attributes SQL:",
      finalSql.sql,
      "with params:",
      finalSql.params,
    );
  }
  const productAttributeValuesData = await queryBuilder;

  return productAttributeValuesData.reduce(
    (acc, attr) => {
      if (!attr.productId || !attr.key) return acc;
      if (!acc[attr.productId]) {
        acc[attr.productId] = [];
      }
      acc[attr.productId].push({
        key: attr.key,
        value: attr.textValue || attr.numericValue?.toString() || "",
        unit: attr.unit || undefined,
      });
      return acc;
    },
    {} as Record<number, ProductAttributeValue[]>,
  );
}

// Helper function to assemble final search results
function assembleProductResults(
  productDetailsList: ProductSchemaType[],
  companiesById: Record<number, CompanySchemaType>,
  attributesByProductId: Record<number, ProductAttributeValue[]>,
): ProductSearchResult[] {
  return productDetailsList.map((product) => {
    const company = product.companyId ? companiesById[product.companyId] : null;
    return {
      id: product.id,
      name: product.name ?? "",
      url: product.url,
      overview: product.overview,
      manufacturer: product.manufacturer,
      heritage: product.heritage,
      s3CadModel: product.s3CadModel,
      s3Datasheet: product.s3Datasheet,
      s3Icd: product.s3Icd,
      s3OptionSheet: product.s3OptionSheet,
      s3UserManual: product.s3UserManual,
      companyId: product.companyId,
      companyName: company?.name ?? "Unknown",
      companyLogo: company?.logoUrl ?? null,
      companyUrl: company?.websiteUrl ?? null,
      city: company?.city ?? "Unknown",
      country: company?.country ?? "Unknown",
      attributes: attributesByProductId[product.id] || [],
    };
  });
}

// HELPER FUNCTIONS FOR COMPANY SEARCH
// Helper function to build base WHERE conditions for company name
function buildCompanyNameCondition(
  searchTerm: string | undefined,
  synonyms: string[] | undefined,
): SQL | undefined {
  if (searchTerm) {
    const allCompanyNameSqlConditions: SQL[] = [];

    // Condition 1: Original patterns from createSearchPattern
    const searchPatterns = createSearchPattern(searchTerm);
    if (searchPatterns.length > 0) {
      const existingPatternSql = or(
        ...searchPatterns.map((pattern) => ilike(companies.name, pattern)),
      );
      if (existingPatternSql) {
        allCompanyNameSqlConditions.push(existingPatternSql);
      }
    }

    // Condition 2: Synonyms and acronyms (OR condition)
    if (synonyms && synonyms.length > 0) {
      const synonymSqlConditions = synonyms.map((synonym) =>
        ilike(companies.name, `%${synonym}%`),
      );

      if (synonymSqlConditions.length > 0) {
        const synonymSql =
          synonymSqlConditions.length === 1
            ? synonymSqlConditions[0]
            : or(...synonymSqlConditions);
        if (synonymSql) {
          allCompanyNameSqlConditions.push(synonymSql);
        }
      }
    }

    // Combine all company name related conditions with OR if any exist
    if (allCompanyNameSqlConditions.length > 0) {
      const finalCompanyNameCondition =
        allCompanyNameSqlConditions.length === 1
          ? allCompanyNameSqlConditions[0]
          : or(...allCompanyNameSqlConditions);
      return finalCompanyNameCondition;
    }
  }
  return undefined;
}

// Helper function to build WHERE condition for company location
function buildCompanyLocationCondition(
  location: string | undefined,
): SQL | undefined {
  // Check if location is effectively null, undefined, empty, or the string "null" (case-insensitive)
  if (
    !location ||
    location.trim().toLowerCase() === "null" ||
    location.trim() === ""
  ) {
    return undefined;
  }

  // Here we are sure that location is not null
  const conditions: (SQL | undefined)[] = [];

  // Condition for country (ILIKE)
  conditions.push(ilike(companies.country, `%${location}%`));

  // Condition for city (ILIKE)
  conditions.push(ilike(companies.city, `%${location}%`));

  // Condition for region using utility function
  const regionFilter = createRegionFilter(location);
  if (regionFilter) {
    conditions.push(regionFilter);
  }

  if (conditions.length > 0) {
    // SQL: (companies.country ILIKE '%location%' OR companies.city ILIKE '%location%' OR (region condition from createRegionFilter or ILIKE fallback))
    return or(...conditions);
  }
  return undefined;
}

// Helper function to fetch company data based on conditions
async function fetchCompaniesByConditions(
  nameCondition: SQL | undefined,
  locationCondition: SQL | undefined,
  keywords?: string[], // Keywords for related products and tags
): Promise<CompanySchemaType[]> {
  // SQL: SELECT * FROM companies
  const baseCompanyQuery = dbExternal.select().from(companies);
  const finalConditions: SQL[] = [];

  const nameOrKeywordConditions: SQL[] = [];

  if (nameCondition) {
    nameOrKeywordConditions.push(nameCondition);
  }

  if (keywords && keywords.length > 0) {
    // Subquery to find company IDs that have products matching the keywords
    // SQL: (SELECT DISTINCT products.company_id AS companyId FROM products WHERE (products.name ILIKE '%pattern1%' OR products.name ILIKE '%pattern2%' ...))

    const allKeywordPatterns = keywords.flatMap((keyword) =>
      createSearchPattern(keyword),
    );

    if (allKeywordPatterns.length > 0) {
      const companyIdsWithMatchingProducts = dbExternal
        .selectDistinct({ companyId: products.companyId }) // SQL: SELECT DISTINCT products.company_id
        .from(products) // SQL: FROM products
        .where(
          // SQL: WHERE (condition OR condition ...)
          or(
            ...allKeywordPatterns.map((pattern) =>
              ilike(products.name, pattern),
            ),
          ),
        );

      // SQL: companies.id IN (SELECT companyId FROM ...subquery...)
      const keywordSqlCondition = inArray(
        companies.id,
        sql`( ${companyIdsWithMatchingProducts} )`,
      );
      nameOrKeywordConditions.push(keywordSqlCondition);

      // Subquery to find company IDs that have tags matching the keywords
      // SQL: (SELECT DISTINCT company_to_tags.company_id FROM company_to_tags JOIN company_tags ON ... WHERE (company_tags.name ILIKE '%pattern1%' OR company_tags.name ILIKE '%pattern2%' ...))
      const companyIdsWithMatchingTags = dbExternal
        .selectDistinct({ companyId: companyToTags.companyId })
        .from(companyToTags)
        .innerJoin(companyTags, eq(companyToTags.tagId, companyTags.id))
        .where(
          or(
            ...allKeywordPatterns.map((pattern) =>
              ilike(companyTags.name, pattern),
            ),
          ),
        );

      // SQL: companies.id IN (SELECT companyId FROM ...tag subquery...)
      const tagSqlCondition = inArray(
        companies.id,
        sql`( ${companyIdsWithMatchingTags} )`,
      );
      nameOrKeywordConditions.push(tagSqlCondition);
    }
  }

  if (nameOrKeywordConditions.length > 0) {
    const combinedNameOrKeyword = or(
      ...nameOrKeywordConditions.filter((c): c is SQL => !!c),
    );
    if (combinedNameOrKeyword) {
      finalConditions.push(combinedNameOrKeyword);
    }
  }

  if (locationCondition) {
    finalConditions.push(locationCondition);
  }

  const queryBuilder =
    finalConditions.length > 0
      ? baseCompanyQuery.where(and(...finalConditions.filter((c): c is SQL => !!c)))
      : baseCompanyQuery;

  const finalQuery = queryBuilder.toSQL();
  console.log(
    "Executing Company Search SQL:",
    finalQuery.sql,
    "with params:",
    finalQuery.params,
  );

  return queryBuilder;
}

// Helper function to assemble final company search results
function assembleCompanyResults(
  companyDetailsList: CompanySchemaType[],
): CompanySchemaType[] {
  return companyDetailsList.map((company) => ({
    id: company.id,
    name: company.name ?? "Unknown",
    websiteUrl: company.websiteUrl,
    logoUrl: company.logoUrl,
    city: company.city ?? "Unknown",
    country: company.country ?? "Unknown",
    description: company.description,
    email: company.email,
    phone: company.phone,
    address: company.address,
    region: company.region,
    createdAt: company.createdAt,
    updatedAt: company.updatedAt,
  }));
}

// Helper function to extract all unique attribute keys for a list of product IDs
async function getAllAttributeKeysForProducts(
  productIds: number[],
): Promise<string[]> {
  const attributesByProductId = await fetchAttributesForProductIds(productIds);
  const keySet = new Set<string>();
  for (const attrs of Object.values(attributesByProductId)) {
    for (const attr of attrs) {
      if (attr.key) keySet.add(attr.key);
    }
  }
  return Array.from(keySet);
}

// MAIN FUNCTIONS

// PRODUCT SEARCH
export async function searchProducts(
  params: SearchParams,
  userQuery: string,
): Promise<ProductSearchResult[]> {
  const { searchTerm, location, keywords, synonyms } = params;
  const hasActualLocation = !!(location && location.toLowerCase() !== "null");

  // Detect query type for better processing
  const queryType = (() => {
    const query = userQuery.toLowerCase();
    if (query.includes('companies') || query.includes('manufacturing')) {
      return 'company_search';
    } else if (query.includes('greater than') || query.includes('less than') || 
               query.includes('equal to') || query.includes('>') || 
               query.includes('<') || query.includes('=')) {
      return 'attribute_search';
    } else if (query.includes('from') && query.includes('companies')) {
      return 'company_product_search';
    } else if (searchTerm && /^[a-z]+\s*\d+[a-z]?$/i.test(searchTerm)) {
      return 'specific_product';
    } else {
      return 'general_search';
    }
  })();
  
  console.log(`[SEARCH] Query type detected: ${queryType}`);

  const step1StartTime = new Date().getTime();

  // Helper: fallback keyword extraction from user query when keywords are missing
  function extractFallbackKeywords(text: string | undefined): string[] {
    if (!text) return [];
    const stop = new Set([
      "find",
      "with",
      "and",
      "or",
      "in",
      "from",
      "the",
      "a",
      "an",
      "to",
      "of",
      "for",
      "on",
      "by",
    ]);
    return (text.toLowerCase().match(/[a-z0-9\-]+/g) || [])
      .filter((w) => w.length > 2 && !stop.has(w))
      .slice(0, 6);
  }

  // Step 1: Build base filter conditions (name, location) and get pre-filtered IDs
  const baseConditions = buildBaseWhereConditions(
    searchTerm,
    location,
    hasActualLocation,
    (keywords && keywords.length > 0) ? keywords : extractFallbackKeywords(userQuery),
    synonyms,
  );
  // Determine appropriate limit based on query type
  let resultLimit = 20; // Default limit
  
  // For specific product searches, use smaller limits
  if (searchTerm && searchTerm.length > 0) {
    // Check if it's a specific model/product
    if (/^[a-z]+\s*\d+[a-z]?$/i.test(searchTerm) || // e.g., "cmg-8", "rw45"
        /^[a-z]+\s*\d+\s*-\s*\d+[a-z]?$/i.test(searchTerm)) { // e.g., "cmg 75-75s"
      resultLimit = 10;
    } else if (searchTerm.split(' ').length === 1) {
      // Single word searches
      resultLimit = 15;
    }
  }
  
  // For company searches, use larger limits
  if (userQuery.toLowerCase().includes('companies') || 
      userQuery.toLowerCase().includes('manufacturing')) {
    resultLimit = 50;
  }
  
  const preFilteredProductIds: number[] | undefined =
    await fetchFilteredProductIds(baseConditions, undefined, resultLimit);

  if (DEBUG) {
    console.log(
      `Found ${preFilteredProductIds?.length ?? 0} products matching base criteria.`,
    );
  }

  // If no products match base conditions, do not return early.
  // We may still satisfy attribute-only queries (e.g., "Products with mass > X").
  const step1EndTime = new Date().getTime();
  if (DEBUG) {
    console.log(
      `Step 1 (Base Filter) Duration: ${(step1EndTime - step1StartTime) / 1000}s`,
    );
  }

  // Fast path: if the query appears to be a simple name search without attribute hints,
  // skip LLM-based attribute extraction and return results based on base filters only.
  const hasAttributeHints = (() => {
    const text = (userQuery || "").toLowerCase();
    if (!text) return false;
    const hasDigits = /\d/.test(text);
    const hasCompare = /(greater than|less than|at least|maximum|minimum|\bmin\b|\bmax\b|[<>]=?|=)/i.test(text);
    const unitPattern = /\b\d+\s*(mm|cm|kg|g|v|w|rpm|nm|nms|ma|hz)\b/i;
    const hasUnits = unitPattern.test(text);
    return hasDigits && hasUnits || hasCompare;
  })();

  if (!hasAttributeHints) {
    if (preFilteredProductIds && preFilteredProductIds.length > 0) {
      const productDetailsList = await fetchProductDetailsByIds(preFilteredProductIds);
      const companiesById = await fetchCompanyDataForProducts(productDetailsList);
      const attributesByProductId = await fetchAttributesForProductIds(preFilteredProductIds);
      return assembleProductResults(
        productDetailsList,
        companiesById,
        attributesByProductId,
      );
    }
    
    // FALLBACK: If sophisticated search fails, try simple text search
    console.log("[FALLBACK] Sophisticated search failed, trying simple text search...");
    const fallbackResults = await simpleTextSearch(userQuery);
    if (fallbackResults.length > 0) {
      console.log(`[FALLBACK] Found ${fallbackResults.length} results with simple search`);
      return fallbackResults;
    }
    
    return [];
  }

  // Step 2: LLM-driven attribute extraction based on candidate products
  const allAttributeKeys = await getAllAttributeKeysForProducts(
    preFilteredProductIds,
  );
  const relevantAttributeKeys = await selectRelevantAttributeKeysWithLLM(
    userQuery,
    allAttributeKeys,
  );
  const attributeRequirements = await extractAttributeValuesWithLLM(
    userQuery,
    relevantAttributeKeys,
  );

  const step2EndTime = new Date().getTime();
  if (DEBUG) {
    console.log(
      `Step 2 (LLM Attribute Extraction) Duration: ${(step2EndTime - step1EndTime) / 1000}s`,
    );
    console.log("[ATTRIBUTE REQUIREMENTS]", attributeRequirements);
  }

  // Step 3: Build attribute filter condition and get final IDs
  let matchingProductIds: number[] = [];
  if (attributeRequirements && attributeRequirements.length > 0) {
    const attributeCondition = await buildAttributeFilterCondition(
      attributeRequirements,
      preFilteredProductIds,
    );
    matchingProductIds = await fetchFilteredProductIds([], attributeCondition);
  } else if (preFilteredProductIds && preFilteredProductIds.length > 0) {
    // No attribute requirements; use name/location pre-filter if available
    matchingProductIds = preFilteredProductIds;
  } else {
    // Neither base conditions nor attribute filters provided any constraints
    // Try simple text search as fallback for attribute-only queries
    if (userQuery.toLowerCase().includes('greater than') || 
        userQuery.toLowerCase().includes('less than') || 
        userQuery.toLowerCase().includes('equal to') ||
        userQuery.toLowerCase().includes('>') ||
        userQuery.toLowerCase().includes('<') ||
        userQuery.toLowerCase().includes('=')) {
      
      console.log("[FALLBACK] Attribute query with no base conditions, trying simple search...");
      const fallbackResults = await simpleTextSearch(userQuery);
      if (fallbackResults.length > 0) {
        console.log(`[FALLBACK] Found ${fallbackResults.length} results with simple search for attribute query`);
        return fallbackResults;
      }
    }
    
    // Return empty result rather than scanning entire DB
    return [];
  }

  const step3EndTime = new Date().getTime();
  if (DEBUG) {
    console.log(
      `Step 3 (Attribute Filter) Duration: ${(step3EndTime - step2EndTime) / 1000}s`,
    );
  }

  if (matchingProductIds.length === 0) {
    return [];
  }

  // Step 4: Fetch full details for the matched product IDs
  const productDetailsList = await fetchProductDetailsByIds(matchingProductIds);
  const step4EndTime = new Date().getTime();
  if (DEBUG) {
    console.log(
      "Step 4 (Fetch Details) Duration:",
      (step4EndTime - step3EndTime) / 1000,
      "s",
    );
  }

  // Step 5: Fetch company data for these products
  const companiesById = await fetchCompanyDataForProducts(productDetailsList);
  const step5EndTime = new Date().getTime();
  if (DEBUG) {
    console.log(
      "Step 5 (Fetch Companies) Duration:",
      (step5EndTime - step4EndTime) / 1000,
      "s",
    );
  }

  // Step 6: Fetch attribute data for these products
  const attributesByProductId =
    await fetchAttributesForProductIds(matchingProductIds);
  const step6EndTime = new Date().getTime();
  if (DEBUG) {
    console.log(
      "Step 6 (Fetch Attributes) Duration:",
      (step6EndTime - step5EndTime) / 1000,
      "s",
    );
  }

  // Step 7: Assemble and return the final results
  const finalResults = assembleProductResults(
    productDetailsList,
    companiesById,
    attributesByProductId,
  );
  if (DEBUG) {
    console.log(
      `Total Duration: ${(step6EndTime - step1StartTime) / 1000}s. Returning ${finalResults.length} products.`,
    );
  }
  return finalResults;
}

// SIMPLE TEXT SEARCH FALLBACK
async function simpleTextSearch(userQuery: string): Promise<ProductSearchResult[]> {
  console.log(`[SIMPLE SEARCH] Searching for: "${userQuery}"`);
  
  try {
    // Enhanced search term extraction
    let searchTerms = userQuery.toLowerCase()
      .replace(/^find\s+/i, '') // Remove "Find" prefix
      .replace(/^companies?\s+manufacturing\s+/i, '') // Remove company prefixes
      .replace(/\s+in\s+.*$/i, '') // Remove location suffixes
      .replace(/\s+from\s+.*$/i, '') // Remove "from" clauses
      .trim();
    
    // Try to extract the most specific part of the query
    const words = searchTerms.split(/\s+/);
    if (words.length > 2) {
      // For longer queries, try the most specific part (often the last meaningful word)
      const meaningfulWords = words.filter(word => 
        word.length > 2 && 
        !['the', 'and', 'or', 'with', 'for', 'from', 'that', 'this', 'these', 'those'].includes(word)
      );
      if (meaningfulWords.length > 0) {
        searchTerms = meaningfulWords[meaningfulWords.length - 1];
      }
    }
    
    if (!searchTerms) {
      console.log("[SIMPLE SEARCH] No search terms extracted");
      return [];
    }
    
    console.log(`[SIMPLE SEARCH] Extracted search terms: "${searchTerms}"`);
    
    // Use Drizzle ORM for simple ILIKE search
    const searchPattern = `%${searchTerms}%`;
    const nameCondition = or(
      ilike(products.name, searchPattern),
      ilike(products.overview, searchPattern)
    );
    
    const result = await dbExternal
      .select({
        id: products.id,
        name: products.name,
        url: products.url,
        overview: products.overview,
        manufacturer: products.manufacturer,
        heritage: products.heritage,
        s3CadModel: products.s3CadModel,
        s3Datasheet: products.s3Datasheet,
        s3Icd: products.s3Icd,
        s3OptionSheet: products.s3OptionSheet,
        s3UserManual: products.s3UserManual,
        companyId: companies.id,
        companyName: companies.name,
        companyLogo: companies.logoUrl,
        companyUrl: companies.websiteUrl,
        city: companies.city,
        country: companies.country,
      })
      .from(products)
      .leftJoin(companies, eq(products.companyId, companies.id))
      .where(nameCondition)
      .orderBy(products.name)
      .limit(20);
    
    if (!result || result.length === 0) {
      console.log("[SIMPLE SEARCH] No results found");
      return [];
    }
    
    console.log(`[SIMPLE SEARCH] Found ${result.length} results`);
    
    // Convert to ProductSearchResult format
    const products_result: ProductSearchResult[] = result.map((row) => ({
      id: row.id,
      name: row.name,
      url: row.url || "N/A",
      overview: row.overview || "",
      manufacturer: row.manufacturer || "N/A",
      heritage: row.heritage || "N/A",
      s3CadModel: row.s3CadModel,
      s3Datasheet: row.s3Datasheet,
      s3Icd: row.s3Icd,
      s3OptionSheet: row.s3OptionSheet,
      s3UserManual: row.s3UserManual,
      companyId: row.companyId,
      companyName: row.companyName || "N/A",
      companyLogo: row.companyLogo || "",
      companyUrl: row.companyUrl || "",
      city: row.city || "N/A",
      country: row.country || "N/A",
      attributes: [] // Empty for simple search
    }));
    
    return products_result;
    
  } catch (error) {
    console.error("[SIMPLE SEARCH] Error:", error);
    return [];
  }
}

// COMPANY SEARCH
export async function searchCompanies(
  params: SearchParams & { keywords?: string[]; synonyms?: string[] },
): Promise<CompanySchemaType[]> {
  const { searchTerm, location, keywords, synonyms } = params;

  // Step 1: Build individual conditions
  const nameCondition = buildCompanyNameCondition(searchTerm, synonyms);
  const locationCond = buildCompanyLocationCondition(location);

  // Step 2: Fetch companies matching conditions (name OR keywords) AND location
  const companyDetailsList = await fetchCompaniesByConditions(
    nameCondition,
    locationCond,
    keywords,
  );

  if (companyDetailsList.length === 0) {
    return [];
  }

  // Step 3: Assemble and return the final results
  return assembleCompanyResults(companyDetailsList);
}

export const dbSearchTool = tool(
  async (args: any) => {
    const {
      tableName,
      searchTerm,
      synonyms,
      location,
      attributeRequirements,
      keywords,
      userQuery,
    } = args || {};
    if (tableName === "products") {
      // Use userQuery if provided, otherwise fall back to searchTerm
      return await searchProducts(
        { tableName, searchTerm, location, keywords, synonyms },
        userQuery || searchTerm,
      );
    } else if (tableName === "companies") {
      return await searchCompanies({
        tableName,
        searchTerm,
        location,
        attributeRequirements,
        keywords,
        synonyms,
      });
    }
    throw new Error("Invalid table name");
  },
  {
    name: "database_search",
    description:
      "Search the database for products or companies. Can filter by name, location, attributes (for products), and use keywords for company searches related to product types.",
    schema: z.object({
      tableName: z
        .enum(["products", "companies"] as const)
        .describe("The table to search: 'products' or 'companies'"),
      searchTerm: z
        .string()
        .describe("The primary search term (product or company name)"),
      synonyms: z
        .array(z.string())
        .optional()
        .describe("Optional list of synonyms and acronyms for the search term"),
      location: z
        .string()
        .optional()
        .describe("Optional location filter (city, country, region)"),
      attributeRequirements: z
        .array(productAttributeRequirementSchema)
        .optional()
        .describe("Optional product attribute requirements to filter by"),
      keywords: z
        .array(z.string())
        .optional()
        .describe(
          'Optional list of keywords, typically used for company searches to find companies related to specific product keywords (e.g., ["electric propulsion", "thrusters"])',
        ),
      userQuery: z
        .string()
        .optional()
        .describe("The full user input for attribute selection"),
    }),
  },
);
