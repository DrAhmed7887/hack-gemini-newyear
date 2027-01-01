import rawScenarios from "./realDemoScenarios.json";
import type { ScenarioItem } from "../types/api";

export const FALLBACK_SCENARIOS: ScenarioItem[] = rawScenarios as unknown as ScenarioItem[];
