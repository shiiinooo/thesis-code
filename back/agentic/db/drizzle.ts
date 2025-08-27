import { drizzle as DrizzlePG } from "drizzle-orm/postgres-js";
import postgres from "postgres";
import 'dotenv/config';

import * as schema from "./schema";

// Load DATABASE_URL from environment (no hardcoded fallback)
const DATABASE_URL = process.env.DATABASE_URL;

const pg = postgres(DATABASE_URL, {
  connect_timeout: 10, // Connection timeout in seconds
  idle_timeout: 20, // Idle connection timeout in seconds
  max: 10, // Maximum number of connections
  max_lifetime: 60 * 30, // Connection lifetime in seconds (30 minutes)
});

// Single Drizzle client for the local Postgres database
export const db = DrizzlePG(pg, { schema });
