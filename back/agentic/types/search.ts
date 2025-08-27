import { createSelectSchema } from "drizzle-zod";
import { z } from "zod";

import { companies, products } from "../db/schema";


// Full schemas for internal use (matching $inferSelect)
export const fullProductSchema = createSelectSchema(products);
export const fullCompanySchema = createSelectSchema(companies);

export type FullProduct = z.infer<typeof fullProductSchema>;
export type FullCompany = z.infer<typeof fullCompanySchema>;

// Product attribute requirement schema
export const productAttributeRequirementSchema = z.object({
  key: z.string().describe("The name of the attribute being searched for"),
  numericValue: z.number().optional().describe("Exact numeric value required"),
  textValue: z.string().optional().describe("Exact text value required"),
  minValue: z.number().optional().describe("Minimum numeric value required"),
  maxValue: z.number().optional().describe("Maximum numeric value required"),
  unit: z
    .string()
    .optional()
    .describe("Unit of measurement for numeric values"),
});

export type ProductAttributeRequirement = z.infer<
  typeof productAttributeRequirementSchema
>;

// External attribute schemas removed in single-DB setup

// Type for product attributes in search results
export type ProductAttributeValue = {
  key: string;
  value: string;
  unit?: string;
};

// Create search result schemas
export const productSearchResultSchema = createSelectSchema(products);

export const companySearchResultSchema = createSelectSchema(companies).omit({
  id: true,
  email: true,
  phone: true,
  description: true,
  address: true,
  createdAt: true,
  updatedAt: true,
});

// Export types
export type CompanySearchResult = z.infer<typeof companySearchResultSchema> & {
  source?: "db" | "web";
};
export type ProductSearchResult = z.infer<typeof productSearchResultSchema> & {
  id: number;
  companyName: CompanySearchResult["name"];
  companyLogo: CompanySearchResult["logoUrl"];
  companyUrl: CompanySearchResult["websiteUrl"];
  datasheetUrl?: string | null;
  city: CompanySearchResult["city"];
  country: CompanySearchResult["country"];
  attributes?: ProductAttributeValue[];
  source?: "db" | "web";
};
export type SearchResult = ProductSearchResult[] | CompanySearchResult[];

// Base types for query analysis
export type QueryAnalysis = {
  tableName: "products" | "companies";
  entityName: string;
  synonyms?: string[];
  keywords?: string[];
  location?: string;
  justification: string;
  attributeRequirements?: ProductAttributeRequirement[];
  // Add technical parameters directly to QueryAnalysis
  component_type?: string;
  parameters?: Array<{
    name?: string;
    value?: string | number;
    unit?: string | null;
    description?: string;
  }>;
  raw_specification?: string;
};

// Search state types
export type SearchState = {
  analyzeQuery?: {
    queryAnalysis: QueryAnalysis;
  };
  executeDatabaseSearch?: {
    dbResults: string;
  };
  executeWebSearch?: {
    webResults: string;
  };
  formatResults?: {
    output: SearchResult[];
  };
  error?: {
    message: string;
    timestamp: string;
  };
};

// Search progress interface for UI components
export interface SearchProgress {
  currentStep: number;
  isSearching: boolean;
  state: SearchState | null;
}

// Thread message types
export interface ThreadMessage {
  role: "user" | "assistant";
  content: string;
  metadata?: {
    queryAnalysis?: QueryAnalysis;
    resultCount?: number;
    resultType?: "products" | "companies";
  };
}

export interface ThreadMessagesResponse {
  messages: ThreadMessage[];
}

// Thread response types
export interface ThreadResponse {
  data: {
    results: SearchResult;
    pagination: {
      page: number;
      totalPages: number;
      totalItems: number;
    };
    type: string;
  };
}

// Thread type definition
export interface Thread {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
}

// Technical parameter schemas
export const parameterSchema = z.object({
  name: z.string().optional(),
  value: z.union([z.string(), z.number()]).optional(),
  unit: z.string().nullable().optional(),
  description: z.string().optional(),
});

export const technicalParametersSchema = z.object({
  component_type: z.string().optional(),
  parameters: z.array(parameterSchema).optional(),
  raw_specification: z.string().optional(),
});

export type TechnicalParameters = z.infer<typeof technicalParametersSchema>;

export interface SearchParams {
  tableName: "products" | "companies";
  searchTerm: string;
  synonyms?: string[];
  location?: string;
  attributeRequirements?: ProductAttributeRequirement[];
  keywords?: string[];
}

// Exa API types
export interface ExaSearchResult {
  id: string;
  title: string;
  url: string;
  text?: string;
  summary?: string;
  score?: number;
  publishedDate?: string;
  author?: string;
  image?: string;
  favicon?: string;
}

export interface ExaSearchResponse {
  requestId: string;
  autopromptString: string;
  resolvedSearchType: string;
  results: ExaSearchResult[];
  costDollars: {
    total: number;
    search: {
      neural: number;
    };
  };
}

// Exa extraction schemas (matching our DB schemas)
export const exaProductExtractionSchema = z.object({
  name: z.string(),
  productImageUrl: z
    .string()
    .nullable()
    .optional()
    .describe("URL of the product image, not the company website"),
  overview: z.string().nullable().optional(),
  datasheetUrl: z
    .string()
    .nullable()
    .optional()
    .describe("URL of the product datasheet, often a PDF link"),
  companyName: z.string().nullable().optional(),
  companyUrl: z
    .string()
    .nullable()
    .optional()
    .describe("Company website URL, not the product image"),
  companyCity: z.string().nullable().optional(),
  companyCountry: z.string().nullable().optional(),
  attributes: z
    .array(
      z.object({
        key: z.string(),
        numericValue: z.number().nullable().optional(),
        textValue: z.string().nullable().optional(),
        minValue: z.number().nullable().optional(),
        maxValue: z.number().nullable().optional(),
        unit: z.string().nullable().optional(),
      }),
    )
    .nullable()
    .optional(),
});

export const exaCompanyExtractionSchema = z.object({
  name: z.string(),
  websiteUrl: z.string().nullable(),
  description: z.string().nullable().optional(),
  city: z.string().nullable().optional(),
  country: z.string().nullable().optional(),
  logoUrl: z.string().nullable().optional(),
});

export type ExaExtractedProduct = z.infer<typeof exaProductExtractionSchema>;
export type ExaExtractedCompany = z.infer<typeof exaCompanyExtractionSchema>;

// Evaluation schemas and types
export const evaluationResultSchema = z.object({
  url: z.string(),
  title: z.string(),
  relevanceScore: z.number().min(0).max(1),
  explanation: z.string(),
});

export const searchEvaluationSchema = z.object({
  relevantResults: z.array(evaluationResultSchema),
  searchFeedback: z.object({
    quality: z.number().min(0).max(1),
    needsMore: z.boolean(),
    suggestedNextBatchSize: z.number().min(5).max(50),
    refinedQuery: z.string().optional(),
    reasoning: z.string(),
  }),
});

export type EvaluationResult = z.infer<typeof evaluationResultSchema>;
export type SearchEvaluation = z.infer<typeof searchEvaluationSchema>;

// Web search schemas removed in single-DB local setup
