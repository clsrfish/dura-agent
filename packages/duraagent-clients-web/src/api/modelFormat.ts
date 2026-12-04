import type { ModelResource } from "./types";

export interface ModelProviderGroup {
  providerId: string;
  label: string;
  items: { model: ModelResource; index: number }[];
}

export const formatProviderGroupLabel = (
  providerId: string,
  providerType: string,
): string => (providerId === providerType ? providerId : `${providerId} (${providerType})`);

export const groupModelsByProvider = (
  models: readonly ModelResource[],
): ModelProviderGroup[] => {
  const groups = new Map<string, ModelProviderGroup>();
  models.forEach((model, index) => {
    let group = groups.get(model.provider_id);
    if (!group) {
      group = {
        providerId: model.provider_id,
        label: formatProviderGroupLabel(model.provider_id, model.provider_type),
        items: [],
      };
      groups.set(model.provider_id, group);
    }
    group.items.push({ model, index });
  });
  return Array.from(groups.values());
};

export const formatModelLabel = (
  model: ModelResource,
  hasMultipleProviders: boolean,
): string => {
  if (model.display_name) {
    const context = hasMultipleProviders
      ? `${model.vendor} · ${model.provider_id}`
      : model.vendor;
    return `${model.display_name} (${context})`;
  }
  return `${model.provider_id} / ${model.vendor} / ${model.model_id}`;
};

export const formatModelSelector = (
  selector: string,
  catalog: readonly ModelResource[],
): string => {
  const match = catalog.find((item) => item.name === selector);
  if (match) {
    const providers = new Set(catalog.map((item) => item.provider_id));
    return formatModelLabel(match, providers.size > 1);
  }
  const parts = selector.split("/");
  if (parts.length === 3) {
    try {
      return parts.map((part) => decodeURIComponent(part)).join(" / ");
    } catch {
      return selector;
    }
  }
  return selector;
};

export const formatTokenCount = (tokens: number): string => {
  if (tokens >= 1_000) {
    return `${Math.round(tokens / 1_000)}K`;
  }
  return String(tokens);
};

const CONTEXT_TIER_CANDIDATES = [
  64_000,
  128_000,
  200_000,
  512_000,
  1_000_000,
  2_000_000,
] as const;

export const getContextWindowOptions = (maxTokens: number): number[] => {
  const minTier = maxTokens >= 500_000 ? 200_000 : maxTokens >= 200_000 ? 128_000 : 64_000;
  const presets = CONTEXT_TIER_CANDIDATES.filter(
    (tier) => tier >= minTier && tier < maxTokens * 0.9,
  );
  return [...presets, maxTokens];
};

export const getDefaultContextWindow = (maxTokens: number): number =>
  getContextWindowOptions(maxTokens)[0] ?? maxTokens;

export const getDefaultReasoningEffort = (efforts: readonly string[]): string | null => {
  if (efforts.length === 0) return null;
  return efforts.includes("medium") ? "medium" : (efforts[0] ?? null);
};
