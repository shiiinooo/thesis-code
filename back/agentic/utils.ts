/**
 * Utility functions for the LangGraph application
 */
import { eq, SQL } from "drizzle-orm";

import { companies, regionEnum } from "./db/schema";

/**
 * Convert a plural word to singular form
 * @param word The word to convert to singular
 * @returns The singular form of the word
 */
export function removePlural(word: string): string {
  if (word.endsWith("ies")) {
    return word.slice(0, -3) + "y";
  }
  if (word.endsWith("s")) {
    return word.slice(0, -1);
  }
  return word;
}

/**
 * Convert a singular word to plural form
 * @param word The word to convert to plural
 * @returns The plural form of the word
 */
export function addPlural(word: string): string {
  if (word.endsWith("y")) {
    return word.slice(0, -1) + "ies";
  }
  return word + "s";
}

/**
 * Create search patterns for both singular and plural forms
 * @param value The search term to create patterns for
 * @returns Array of search patterns including both forms
 */
export function createSearchPattern(value: string): string[] {
  const trimmed = value.trim();
  if (!trimmed) {
    // Avoid generating '%%' which can match everything or cause issues.
    // Returning an empty array means no specific patterns from this function.
    return [];
  }

  // Patterns based on the full trimmed string
  const fullStringPatterns = [
    `%${trimmed}%`, // Original full phrase
    `%${removePlural(trimmed)}%`, // Singular form of the full phrase
    `%${addPlural(trimmed)}%`, // Plural form of the full phrase
  ];

  const derivedPatterns: string[] = [];

  // Split into words and filter out any empty strings that might result from multiple spaces.
  const words = trimmed.split(/\s+/).filter((word) => word.length > 0);

  if (words.length > 1) {
    derivedPatterns.push(`%${words.join("%")}%`);
  }

  // Add hyphenation variations for each word and the full phrase
  const hyphenationPatterns = generateHyphenationVariations(trimmed);
  derivedPatterns.push(...hyphenationPatterns);

  // Combine all patterns and ensure uniqueness using a Set.
  return [...new Set([...fullStringPatterns, ...derivedPatterns])];
}

/**
 * Generate hyphenation variations for search terms
 * Handles cases like "multilayer" <-> "multi-layer", "microwave" <-> "micro-wave"
 * @param text The text to generate hyphenation variations for
 * @returns Array of hyphenation pattern variations
 */
function generateHyphenationVariations(text: string): string[] {
  const variations: string[] = [];

  // Common prefixes that are often hyphenated or concatenated
  const commonPrefixes = [
    "multi",
    "micro",
    "nano",
    "ultra",
    "super",
    "semi",
    "pseudo",
    "proto",
    "meta",
    "anti",
    "pre",
    "post",
    "sub",
    "over",
    "under",
    "auto",
    "bio",
    "geo",
    "neo",
    "eco",
    "techno",
    "electro",
    "hydro",
    "aero",
    "thermo",
    "photo",
    "radio",
    "video",
    "audio",
    "cyber",
    "inter",
    "intra",
    "extra",
    "counter",
    "cross",
    "self",
    "co",
    "non",
    "un",
    "re",
    "de",
    "ex",
  ];

  // Split text into words
  const words = text.split(/\s+/);

  for (const word of words) {
    const lowerWord = word.toLowerCase();

    // Check if word contains a hyphen - generate non-hyphenated version
    if (word.includes("-")) {
      const nonHyphenated = word.replace(/-/g, "");
      variations.push(`%${nonHyphenated}%`);
      // Also add the version with the hyphen
      variations.push(`%${word}%`);
    } else {
      // Check if word starts with a common prefix - generate hyphenated version
      for (const prefix of commonPrefixes) {
        if (lowerWord.startsWith(prefix) && lowerWord.length > prefix.length) {
          const remainder = word.slice(prefix.length);
          // Only add hyphen if the remainder is a meaningful word (length > 2)
          if (remainder.length > 2) {
            const hyphenated = `${word.slice(0, prefix.length)}-${remainder}`;
            variations.push(`%${hyphenated}%`);
          }
        }
      }
    }
  }

  // For multi-word phrases, also check for hyphenation patterns
  if (words.length > 1) {
    // Generate patterns where words might be combined with hyphens
    const hyphenatedPhrase = words.join("-");
    variations.push(`%${hyphenatedPhrase}%`);

    // Generate patterns where hyphenated words might be separated
    const spacedPhrase = text.replace(/-/g, " ");
    if (spacedPhrase !== text) {
      variations.push(`%${spacedPhrase}%`);
    }
  }

  return variations;
}

/**
 * Parse command-line arguments to extract a query string
 * Handles two formats: `--query "your query"` or just "your query" as the first argument
 * @returns The query string or null if no query is provided
 */
export function parseArgs() {
  const args = process.argv.slice(2);

  // Check for --query flag format
  const queryIndex = args.indexOf("--query");
  if (queryIndex !== -1 && queryIndex + 1 < args.length) {
    return args[queryIndex + 1];
  }

  // If no --query flag but first argument exists, use it as the query
  if (args.length > 0) {
    return args[0];
  }

  return null;
}

/**
 * Find a matching region from a location string
 * @param location The location string to search for region matches
 * @returns The matching region enum value or undefined if no match found
 */
export function findMatchingRegion(
  location: string,
): (typeof regionEnum.enumValues)[number] | undefined {
  if (!location) return undefined;
  const regions = regionEnum.enumValues;
  const matchedRegion = regions.find((region) => location.includes(region));
  return matchedRegion;
}

/**
 * Create a type-safe equality condition for region filtering
 * @param location The location string to check against region enum values
 * @returns SQL condition for filtering by region or undefined if no match
 */
export function createRegionFilter(location: string): SQL | undefined {
  if (!location) return undefined;
  switch (location) {
    case "North America":
      return eq(companies.region, "North America");
    case "Europe":
      return eq(companies.region, "Europe");
    case "Asia":
      return eq(companies.region, "Asia");
    case "South America":
      return eq(companies.region, "South America");
    case "Africa":
      return eq(companies.region, "Africa");
    case "Australia":
      return eq(companies.region, "Australia");
    case "Antarctica":
      return eq(companies.region, "Antarctica");
    default:
      return undefined;
  }
}

// Helper function to call the unit conversion API
export async function convertUnit(
  value: number,
  fromUnit: string,
  toUnit: string,
): Promise<number | null> {
  try {
    const response = await fetch("http://15.237.53.254/api/convert", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        value: value,
        from_unit: fromUnit,
        to_unit: toUnit,
      }),
    });

    if (!response.ok) {
      const errorData = await response.json();
      console.error(`Unit conversion API error: ${response.status}`, errorData);
      return null;
    }

    const data = (await response.json()) as { converted_value: number };
    return data.converted_value;
  } catch (error) {
    console.error("Error calling unit conversion API:", error);
    return null;
  }
}
