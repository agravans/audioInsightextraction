import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Proxy API requests to backend in development
  async rewrites() {
    // Proxy /api/v1/... → http://localhost:8000/api/v1/... in dev
    // The frontend calls the backend directly (NEXT_PUBLIC_API_URL), so this
    // rewrite is only a fallback for relative-path callers.
    return process.env.NODE_ENV === "development"
      ? [
          {
            source: "/api/v1/:path*",
            destination: "http://localhost:8000/api/v1/:path*",
          },
        ]
      : [];
  },
};

export default nextConfig;
