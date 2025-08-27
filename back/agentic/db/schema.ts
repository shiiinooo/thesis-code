import {
  foreignKey,
  index,
  integer,
  jsonb,
  numeric,
  pgEnum,
  pgTable,
  primaryKey,
  serial,
  text,
  timestamp,
  unique,
  varchar,
} from "drizzle-orm/pg-core";
import { relations } from "drizzle-orm/relations";

import { createInsertSchema, createSelectSchema } from "drizzle-zod";

export const regionEnum = pgEnum("region_enum", [
  "North America",
  "Europe",
  "Asia",
  "South America",
  "Africa",
  "Australia",
  "Antarctica",
  "Unknown",
]);

export const products = pgTable(
  "products",
  {
    id: serial().primaryKey().notNull(),
    name: varchar({ length: 255 }).notNull(),
    url: text(),
    overview: text(),
    manufacturer: varchar({ length: 255 }),
    heritage: varchar({ length: 50 }),
    s3CadModel: text("s3_cad_model"),
    s3Datasheet: text("s3_datasheet"),
    s3Icd: text("s3_icd"),
    s3OptionSheet: text("s3_option_sheet"),
    s3UserManual: text("s3_user_manual"),
    companyId: integer("company_id"),
  },
  (table) => [
    index("idx_component_manufacturer").using(
      "btree",
      table.manufacturer.asc().nullsLast().op("text_ops"),
    ),
    index("idx_component_name").using(
      "btree",
      table.name.asc().nullsLast().op("text_ops"),
    ),
    foreignKey({
      columns: [table.companyId],
      foreignColumns: [companies.id],
      name: "components_company_id_fkey",
    }).onDelete("set null"),
    index("products_company_id_idx").on(table.companyId),
    index("products_name_company_idx").on(table.name, table.companyId),
  ],
);

export const insertProductSchema = createInsertSchema(products);
export const selectProductSchema = createSelectSchema(products);

export const productsRelations = relations(products, ({ one, many }) => ({
  company: one(companies, {
    fields: [products.companyId],
    references: [companies.id],
  }),
  productValues: many(productValues),
  productToTags: many(productToTags),
}));
export const productAttributes = pgTable(
  "product_attributes",
  {
    id: serial().primaryKey().notNull(),
    key: text().notNull(),
    synonyms: jsonb("synonyms"),
  },
  (table) => [unique("attributes_key_key").on(table.key)],
);

export const productAttributesRelations = relations(
  productAttributes,
  ({ many }) => ({
    productValues: many(productValues),
  }),
);

export const productValues = pgTable(
  "product_values",
  {
    id: serial().primaryKey().notNull(),
    componentId: integer("component_id"),
    attributeId: integer("attribute_id"),
    numericValue: numeric("numeric_value"),
    textValue: text("text_value"),
    minValue: numeric("min_value"),
    maxValue: numeric("max_value"),
    unit: text(),
  },
  (table) => [
    index("idx_component_values_attribute_id").using(
      "btree",
      table.attributeId.asc().nullsLast().op("int4_ops"),
    ),
    index("idx_component_values_component_id").using(
      "btree",
      table.componentId.asc().nullsLast().op("int4_ops"),
    ),
    foreignKey({
      columns: [table.attributeId],
      foreignColumns: [productAttributes.id],
      name: "component_values_attribute_id_fkey",
    }).onDelete("cascade"),
    foreignKey({
      columns: [table.componentId],
      foreignColumns: [products.id],
      name: "component_values_component_id_fkey",
    }).onDelete("cascade"),
  ],
);

export const productValuesRelations = relations(productValues, ({ one }) => ({
  productAttribute: one(productAttributes, {
    fields: [productValues.attributeId],
    references: [productAttributes.id],
  }),
  product: one(products, {
    fields: [productValues.componentId],
    references: [products.id],
  }),
}));

export const companies = pgTable(
  "companies",
  {
    id: serial().primaryKey().notNull(),
    name: text().notNull(),
    websiteUrl: varchar("website_url", { length: 255 }),
    email: varchar({ length: 255 }),
    phone: varchar({ length: 255 }),
    description: text(),
    logoUrl: varchar("logo_url", { length: 255 }),
    country: varchar({ length: 255 }),
    city: varchar({ length: 255 }),
    address: text(),
    createdAt: timestamp("created_at", { mode: "string" }).defaultNow(),
    updatedAt: timestamp("updated_at", { mode: "string" }).defaultNow(),
    region: regionEnum(),
  },
  (table) => [
    index("idx_company_name").using(
      "btree",
      table.name.asc().nullsLast().op("text_ops"),
    ),
    unique("companies_name_key").on(table.name),
  ],
);

export const companiesRelations = relations(companies, ({ many }) => ({
  products: many(products),
  companyToTags: many(companyToTags),
}));

export const companyTags = pgTable(
  "company_tags",
  {
    id: serial().primaryKey().notNull(),
    name: varchar({ length: 255 }).notNull(),
  },
  (table) => [unique("tags_company_name_key").on(table.name)],
);

export const companyTagsRelations = relations(companyTags, ({ many }) => ({
  companyToTags: many(companyToTags),
}));

export const productTags = pgTable(
  "product_tags",
  {
    id: serial().primaryKey().notNull(),
    name: varchar({ length: 255 }).notNull(),
  },
  (table) => [unique("tags_product_name_key").on(table.name)],
);

export const companyToTags = pgTable(
  "company_to_tags",
  {
    companyId: integer("company_id").notNull(),
    tagId: integer("tag_id").notNull(),
  },
  (table) => [
    foreignKey({
      columns: [table.companyId],
      foreignColumns: [companies.id],
      name: "company_to_tags_company_id_fkey",
    }).onDelete("cascade"),
    foreignKey({
      columns: [table.tagId],
      foreignColumns: [companyTags.id],
      name: "company_to_tags_tag_id_fkey",
    }).onDelete("cascade"),
    primaryKey({
      columns: [table.companyId, table.tagId],
      name: "company_to_tags_pkey",
    }),
  ],
);

export const companyToTagsRelations = relations(companyToTags, ({ one }) => ({
  company: one(companies, {
    fields: [companyToTags.companyId],
    references: [companies.id],
  }),
  companyTag: one(companyTags, {
    fields: [companyToTags.tagId],
    references: [companyTags.id],
  }),
}));

export const productTagsRelations = relations(productTags, ({ many }) => ({
  productToTags: many(productToTags),
}));

export const productToTags = pgTable(
  "product_to_tags",
  {
    productId: integer("product_id").notNull(),
    tagId: integer("tag_id").notNull(),
  },
  (table) => [
    foreignKey({
      columns: [table.productId],
      foreignColumns: [products.id],
      name: "product_to_tags_product_id_fkey",
    }).onDelete("cascade"),
    foreignKey({
      columns: [table.tagId],
      foreignColumns: [productTags.id],
      name: "product_to_tags_tag_id_fkey",
    }).onDelete("cascade"),
    primaryKey({
      columns: [table.productId, table.tagId],
      name: "product_to_tags_pkey",
    }),
  ],
);

export const productToTagsRelations = relations(productToTags, ({ one }) => ({
  product: one(products, {
    fields: [productToTags.productId],
    references: [products.id],
  }),
  productTag: one(productTags, {
    fields: [productToTags.tagId],
    references: [productTags.id],
  }),
}));
