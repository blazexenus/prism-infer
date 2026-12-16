import { StudioProviders } from "@/app/providers";
import { StudioRoutes } from "@/routes";

/** Root application shell composing platform/query providers with hash-synced workspace routes. */
export function App() {
  return (
    <StudioProviders>
      <StudioRoutes />
    </StudioProviders>
  );
}
