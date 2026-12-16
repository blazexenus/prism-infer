import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { type ReactNode, useState } from "react";
import { StudioProvider } from "@/shared/platform";

export interface StudioProvidersProps {
  children: ReactNode;
  queryClient?: QueryClient;
}

function createDefaultQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: 5_000,
        retry: 1,
        refetchOnWindowFocus: false,
      },
      mutations: {
        retry: 0,
      },
    },
  });
}

/** Root application providers wrapping TanStack Query and the Prism Studio platform context. */
export function StudioProviders({ children, queryClient }: StudioProvidersProps) {
  const [defaultClient] = useState(createDefaultQueryClient);
  const client = queryClient ?? defaultClient;

  return (
    <QueryClientProvider client={client}>
      <StudioProvider>{children}</StudioProvider>
    </QueryClientProvider>
  );
}
