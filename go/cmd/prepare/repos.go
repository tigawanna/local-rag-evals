package main

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"

	"github.com/tigawanna/local-rag-evals/go/corpus"
)

// repoNames is a hand-picked set of well-known public repositories, so the
// labels below can be checked by anyone who knows them. Several categories
// have more than one member (bundlers, state managers, Go web frameworks...)
// so vague queries have several right answers and near misses.
var repoNames = []string{
	// JS/TS frameworks and tooling
	"facebook/react", "vuejs/core", "sveltejs/svelte", "solidjs/solid", "angular/angular", "preactjs/preact",
	"vercel/next.js", "remix-run/react-router", "withastro/astro", "nuxt/nuxt",
	"TanStack/query", "TanStack/router", "TanStack/table",
	"pmndrs/zustand", "reduxjs/redux", "pmndrs/jotai", "mobxjs/mobx",
	"vitejs/vite", "webpack/webpack", "evanw/esbuild", "rollup/rollup",
	"oven-sh/bun", "denoland/deno", "nodejs/node", "microsoft/TypeScript",
	"prettier/prettier", "eslint/eslint", "biomejs/biome",
	"tailwindlabs/tailwindcss", "shadcn-ui/ui", "colinhacks/zod", "trpc/trpc",
	"prisma/prisma", "drizzle-team/drizzle-orm", "honojs/hono", "expressjs/express", "fastify/fastify", "nestjs/nest",
	"socketio/socket.io", "d3/d3", "chartjs/Chart.js", "mrdoob/three.js", "axios/axios", "date-fns/date-fns", "lodash/lodash",
	"jestjs/jest", "vitest-dev/vitest", "microsoft/playwright", "puppeteer/puppeteer", "cypress-io/cypress", "storybookjs/storybook",
	"electron/electron", "tauri-apps/tauri", "wailsapp/wails", "excalidraw/excalidraw",
	// Go
	"gin-gonic/gin", "labstack/echo", "gofiber/fiber", "spf13/cobra", "charmbracelet/bubbletea", "junegunn/fzf",
	"golang/go", "gohugoio/hugo", "caddyserver/caddy", "traefik/traefik", "prometheus/prometheus", "grafana/grafana",
	"kubernetes/kubernetes", "docker/compose", "hashicorp/terraform", "etcd-io/etcd", "minio/minio",
	"pocketbase/pocketbase", "ollama/ollama", "sqlc-dev/sqlc", "pressly/goose", "cli/cli", "jesseduffield/lazygit",
	// Rust
	"rust-lang/rust", "BurntSushi/ripgrep", "sharkdp/bat", "sharkdp/fd", "alacritty/alacritty", "astral-sh/uv", "astral-sh/ruff",
	"tokio-rs/tokio", "serde-rs/serde", "starship/starship", "zed-industries/zed", "helix-editor/helix", "typst/typst",
	// Python and ML
	"django/django", "pallets/flask", "fastapi/fastapi", "psf/requests", "pandas-dev/pandas", "numpy/numpy",
	"scikit-learn/scikit-learn", "pytorch/pytorch", "tensorflow/tensorflow", "huggingface/transformers",
	"langchain-ai/langchain", "ggml-org/llama.cpp", "openai/whisper", "AUTOMATIC1111/stable-diffusion-webui",
	"jupyter/notebook", "streamlit/streamlit", "ansible/ansible", "home-assistant/core", "scrapy/scrapy",
	"python-poetry/poetry", "pydantic/pydantic", "sqlalchemy/sqlalchemy", "celery/celery", "matplotlib/matplotlib",
	// Data and infrastructure
	"redis/redis", "postgres/postgres", "duckdb/duckdb", "meilisearch/meilisearch", "typesense/typesense", "qdrant/qdrant",
	"asg017/sqlite-vec", "supabase/supabase", "apache/kafka", "elastic/elasticsearch",
	// Editors, shells, desktop
	"neovim/neovim", "vim/vim", "tmux/tmux", "ohmyzsh/ohmyzsh", "microsoft/vscode",
	// Self-hosted apps and media
	"syncthing/syncthing", "nextcloud/server", "jellyfin/jellyfin", "immich-app/immich", "n8n-io/n8n",
	"louislam/uptime-kuma", "mastodon/mastodon", "FFmpeg/FFmpeg", "obsproject/obs-studio",
	"godotengine/godot", "blender/blender", "flutter/flutter", "facebook/react-native", "expo/expo",
}

// repoQueries are the labelled searches. Relevant lists name every repo in
// the set that answers the query; for vague queries that is a category.
var repoQueries = []struct {
	kind, text string
	relevant   []string
}{
	// exact-name: what you type when you know the repo.
	{corpus.KindExactName, "zustand", []string{"pmndrs/zustand"}},
	{corpus.KindExactName, "tanstack router", []string{"TanStack/router"}},
	{corpus.KindExactName, "llama.cpp", []string{"ggml-org/llama.cpp"}},
	{corpus.KindExactName, "ripgrep", []string{"BurntSushi/ripgrep"}},
	{corpus.KindExactName, "uptime kuma", []string{"louislam/uptime-kuma"}},
	{corpus.KindExactName, "drizzle", []string{"drizzle-team/drizzle-orm"}},
	{corpus.KindExactName, "pocketbase", []string{"pocketbase/pocketbase"}},
	{corpus.KindExactName, "bubbletea", []string{"charmbracelet/bubbletea"}},
	{corpus.KindExactName, "lazygit", []string{"jesseduffield/lazygit"}},
	{corpus.KindExactName, "sqlite-vec", []string{"asg017/sqlite-vec"}},
	{corpus.KindExactName, "excalidraw", []string{"excalidraw/excalidraw"}},
	{corpus.KindExactName, "shadcn", []string{"shadcn-ui/ui"}},
	{corpus.KindExactName, "hono", []string{"honojs/hono"}},
	{corpus.KindExactName, "typst", []string{"typst/typst"}},
	{corpus.KindExactName, "immich", []string{"immich-app/immich"}},
	{corpus.KindExactName, "starship", []string{"starship/starship"}},
	{corpus.KindExactName, "goose", []string{"pressly/goose"}},
	{corpus.KindExactName, "tauri", []string{"tauri-apps/tauri"}},
	{corpus.KindExactName, "jotai", []string{"pmndrs/jotai"}},
	{corpus.KindExactName, "meilisearch", []string{"meilisearch/meilisearch"}},
	{corpus.KindExactName, "three.js", []string{"mrdoob/three.js"}},
	{corpus.KindExactName, "obs studio", []string{"obsproject/obs-studio"}},
	{corpus.KindExactName, "home assistant", []string{"home-assistant/core"}},
	{corpus.KindExactName, "whisper", []string{"openai/whisper"}},
	{corpus.KindExactName, "uv", []string{"astral-sh/uv"}},

	// keyword: distinctive words from the description or README.
	{corpus.KindKeyword, "fuzzy finder", []string{"junegunn/fzf"}},
	{corpus.KindKeyword, "typescript orm", []string{"prisma/prisma", "drizzle-team/drizzle-orm"}},
	{corpus.KindKeyword, "sqlite vector search extension", []string{"asg017/sqlite-vec"}},
	{corpus.KindKeyword, "schema validation typescript", []string{"colinhacks/zod"}},
	{corpus.KindKeyword, "end-to-end typesafe APIs", []string{"trpc/trpc"}},
	{corpus.KindKeyword, "headless table datagrid", []string{"TanStack/table"}},
	{corpus.KindKeyword, "reverse proxy automatic HTTPS", []string{"caddyserver/caddy", "traefik/traefik"}},
	{corpus.KindKeyword, "static site generator", []string{"gohugoio/hugo", "withastro/astro"}},
	{corpus.KindKeyword, "cat clone syntax highlighting", []string{"sharkdp/bat"}},
	{corpus.KindKeyword, "GPU terminal emulator", []string{"alacritty/alacritty"}},
	{corpus.KindKeyword, "time series metrics monitoring alerting", []string{"prometheus/prometheus"}},
	{corpus.KindKeyword, "infrastructure as code", []string{"hashicorp/terraform", "ansible/ansible"}},
	{corpus.KindKeyword, "distributed key-value store raft", []string{"etcd-io/etcd"}},
	{corpus.KindKeyword, "S3 compatible object storage", []string{"minio/minio"}},
	{corpus.KindKeyword, "generate type-safe code from SQL", []string{"sqlc-dev/sqlc"}},
	{corpus.KindKeyword, "database migrations go", []string{"pressly/goose"}},
	{corpus.KindKeyword, "workflow automation", []string{"n8n-io/n8n"}},
	{corpus.KindKeyword, "vector database", []string{"qdrant/qdrant"}},
	{corpus.KindKeyword, "in-process analytical database", []string{"duckdb/duckdb"}},
	{corpus.KindKeyword, "speech recognition", []string{"openai/whisper"}},
	{corpus.KindKeyword, "web scraping crawling framework", []string{"scrapy/scrapy"}},
	{corpus.KindKeyword, "distributed task queue", []string{"celery/celery"}},
	{corpus.KindKeyword, "data validation type hints", []string{"pydantic/pydantic"}},
	{corpus.KindKeyword, "ActivityPub", []string{"mastodon/mastodon"}},
	{corpus.KindKeyword, "markup-based typesetting", []string{"typst/typst"}},

	// paraphrase: what the repo does, in words its page does not use.
	{corpus.KindParaphrase, "search inside files really quickly from the command line", []string{"BurntSushi/ripgrep"}},
	{corpus.KindParaphrase, "find files by name, a friendlier alternative to the classic unix tool", []string{"sharkdp/fd"}},
	{corpus.KindParaphrase, "run large language models on my own laptop", []string{"ollama/ollama", "ggml-org/llama.cpp"}},
	{corpus.KindParaphrase, "turn audio recordings into text", []string{"openai/whisper"}},
	{corpus.KindParaphrase, "back up the pictures on my phone to my own server", []string{"immich-app/immich", "nextcloud/server", "syncthing/syncthing"}},
	{corpus.KindParaphrase, "watch my films and tv shows from a home server", []string{"jellyfin/jellyfin"}},
	{corpus.KindParaphrase, "check whether my websites are down and get pinged", []string{"louislam/uptime-kuma"}},
	{corpus.KindParaphrase, "keep folders the same across my computers without the cloud", []string{"syncthing/syncthing"}},
	{corpus.KindParaphrase, "hand-drawn looking diagrams on a shared canvas", []string{"excalidraw/excalidraw"}},
	{corpus.KindParaphrase, "record or stream my screen live", []string{"obsproject/obs-studio"}},
	{corpus.KindParaphrase, "convert video from one format to another", []string{"FFmpeg/FFmpeg"}},
	{corpus.KindParaphrase, "free engine for making 2d and 3d games", []string{"godotengine/godot"}},
	{corpus.KindParaphrase, "open source 3d modelling and animation suite", []string{"blender/blender"}},
	{corpus.KindParaphrase, "one codebase for phone apps on ios and android", []string{"flutter/flutter", "facebook/react-native", "expo/expo"}},
	{corpus.KindParaphrase, "pretty customizable shell prompt", []string{"starship/starship", "ohmyzsh/ohmyzsh"}},
	{corpus.KindParaphrase, "git in the terminal with a nice interface", []string{"jesseduffield/lazygit"}},
	{corpus.KindParaphrase, "github from the command line", []string{"cli/cli"}},
	{corpus.KindParaphrase, "very fast python linter written in rust", []string{"astral-sh/ruff"}},
	{corpus.KindParaphrase, "replacement for pip that installs packages much faster", []string{"astral-sh/uv"}},
	{corpus.KindParaphrase, "backend in a single file with auth, realtime and an admin UI", []string{"pocketbase/pocketbase", "supabase/supabase"}},
	{corpus.KindParaphrase, "draw charts and graphs in the browser", []string{"d3/d3", "chartjs/Chart.js"}},
	{corpus.KindParaphrase, "3d graphics in a web page", []string{"mrdoob/three.js"}},
	{corpus.KindParaphrase, "make http calls from javascript", []string{"axios/axios"}},
	{corpus.KindParaphrase, "split my terminal into panes and keep sessions after disconnecting", []string{"tmux/tmux"}},
	{corpus.KindParaphrase, "control the lights and thermostat in my house", []string{"home-assistant/core"}},
	{corpus.KindParaphrase, "decentralized twitter alternative", []string{"mastodon/mastodon"}},
	{corpus.KindParaphrase, "load and fetch server data in react with caching", []string{"TanStack/query"}},
	{corpus.KindParaphrase, "build terminal user interfaces in go", []string{"charmbracelet/bubbletea"}},

	// vague: a category, every member of which counts.
	{corpus.KindVague, "desktop apps with web tech", []string{"electron/electron", "tauri-apps/tauri", "wailsapp/wails"}},
	{corpus.KindVague, "react state management", []string{"pmndrs/zustand", "reduxjs/redux", "pmndrs/jotai", "mobxjs/mobx"}},
	{corpus.KindVague, "go web framework", []string{"gin-gonic/gin", "labstack/echo", "gofiber/fiber"}},
	{corpus.KindVague, "javascript bundler", []string{"vitejs/vite", "webpack/webpack", "evanw/esbuild", "rollup/rollup"}},
	{corpus.KindVague, "javascript runtime", []string{"nodejs/node", "denoland/deno", "oven-sh/bun"}},
	{corpus.KindVague, "testing javascript", []string{"jestjs/jest", "vitest-dev/vitest", "microsoft/playwright", "cypress-io/cypress", "puppeteer/puppeteer"}},
	{corpus.KindVague, "browser automation", []string{"microsoft/playwright", "puppeteer/puppeteer", "cypress-io/cypress"}},
	{corpus.KindVague, "python web framework", []string{"django/django", "pallets/flask", "fastapi/fastapi"}},
	{corpus.KindVague, "node backend framework", []string{"expressjs/express", "fastify/fastify", "nestjs/nest", "honojs/hono"}},
	{corpus.KindVague, "deep learning", []string{"pytorch/pytorch", "tensorflow/tensorflow", "huggingface/transformers"}},
	{corpus.KindVague, "frontend ui framework", []string{"facebook/react", "vuejs/core", "sveltejs/svelte", "solidjs/solid", "angular/angular", "preactjs/preact"}},
	{corpus.KindVague, "search engine", []string{"meilisearch/meilisearch", "typesense/typesense", "elastic/elasticsearch"}},
	{corpus.KindVague, "code editor", []string{"neovim/neovim", "vim/vim", "microsoft/vscode", "zed-industries/zed", "helix-editor/helix"}},
	{corpus.KindVague, "python packaging", []string{"astral-sh/uv", "python-poetry/poetry"}},
	{corpus.KindVague, "code formatting and linting", []string{"prettier/prettier", "eslint/eslint", "biomejs/biome", "astral-sh/ruff"}},
	{corpus.KindVague, "databases", []string{"redis/redis", "postgres/postgres", "duckdb/duckdb", "qdrant/qdrant", "etcd-io/etcd", "asg017/sqlite-vec", "supabase/supabase"}},
	{corpus.KindVague, "data science in python", []string{"pandas-dev/pandas", "numpy/numpy", "scikit-learn/scikit-learn", "matplotlib/matplotlib", "jupyter/notebook"}},
	{corpus.KindVague, "self-hosted", []string{"nextcloud/server", "jellyfin/jellyfin", "immich-app/immich", "n8n-io/n8n", "louislam/uptime-kuma", "syncthing/syncthing", "pocketbase/pocketbase"}},
	{corpus.KindVague, "containers and orchestration", []string{"kubernetes/kubernetes", "docker/compose"}},
	{corpus.KindVague, "AI image generation", []string{"AUTOMATIC1111/stable-diffusion-webui"}},
	{corpus.KindVague, "LLM apps", []string{"langchain-ai/langchain", "ollama/ollama", "ggml-org/llama.cpp", "huggingface/transformers"}},
	{corpus.KindVague, "react routing", []string{"remix-run/react-router", "TanStack/router", "vercel/next.js"}},
}

// ghRepo is the part of GET /repos/{owner}/{repo} we keep.
type ghRepo struct {
	FullName    string   `json:"full_name"`
	Description string   `json:"description"`
	Language    string   `json:"language"`
	Topics      []string `json:"topics"`
}

func prepareRepos(dataDir string) error {
	rawDir := filepath.Join(dataDir, "raw", "repos")
	if err := os.MkdirAll(rawDir, 0o755); err != nil {
		return err
	}
	var docs []corpus.Doc
	for _, name := range repoNames {
		meta, readme, err := fetchRepo(rawDir, name)
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		docs = append(docs, corpus.Doc{ID: name, Collection: "repo", Title: meta.FullName, Text: repoText(meta, readme)})
	}
	var queries []corpus.Query
	for i, q := range repoQueries {
		for _, r := range q.relevant {
			if !slices.Contains(repoNames, r) {
				return fmt.Errorf("query %q labels %s, which is not in repoNames", q.text, r)
			}
		}
		queries = append(queries, corpus.Query{ID: fmt.Sprintf("repo-%03d", i+1), Text: q.text, Relevant: q.relevant, Kind: q.kind})
	}
	out := filepath.Join(dataDir, "repos")
	if err := corpus.WriteJSONL(filepath.Join(out, "docs.jsonl"), docs); err != nil {
		return err
	}
	if err := corpus.WriteJSONL(filepath.Join(out, "queries.jsonl"), queries); err != nil {
		return err
	}
	ds := &corpus.Dataset{Name: "repos", Docs: docs, Queries: queries}
	fmt.Printf("repos: %d docs, %d queries %v\n", len(docs), len(queries), ds.KindCounts())
	return ds.Validate()
}

// repoText is Tangerine's document body (store.Document without the
// prompt): description, language, topics, then the README as stored.
func repoText(meta ghRepo, readme string) string {
	var b strings.Builder
	b.WriteString(meta.Description)
	if meta.Language != "" {
		b.WriteString("\nLanguage: " + meta.Language)
	}
	if len(meta.Topics) > 0 {
		b.WriteString("\nTopics: " + strings.Join(meta.Topics, ", "))
	}
	if readme != "" {
		b.WriteString("\n\n" + readme)
	}
	return b.String()
}

// fetchRepo reads a repo's metadata and README through the gh CLI, caching
// both raw responses so a rerun is offline and the corpus stays fixed.
func fetchRepo(rawDir, name string) (ghRepo, string, error) {
	slug := strings.ReplaceAll(name, "/", "__")
	metaPath := filepath.Join(rawDir, slug+".json")
	readmePath := filepath.Join(rawDir, slug+".readme.json")
	metaBytes, err := cachedGH(metaPath, "repos/"+name)
	if err != nil {
		return ghRepo{}, "", err
	}
	var meta ghRepo
	if err := json.Unmarshal(metaBytes, &meta); err != nil {
		return ghRepo{}, "", err
	}
	// A moved repo answers with its new full_name (GitHub redirects): the
	// label keeps the old name as the doc id, the title shows the new one.
	readmeBytes, err := cachedGH(readmePath, "repos/"+name+"/readme")
	if err != nil {
		return meta, "", nil // a repo without a README still has a description
	}
	var readme struct {
		Content string `json:"content"`
	}
	if err := json.Unmarshal(readmeBytes, &readme); err != nil {
		return meta, "", err
	}
	text, err := base64.StdEncoding.DecodeString(strings.ReplaceAll(readme.Content, "\n", ""))
	if err != nil {
		return meta, "", err
	}
	return meta, string(text), nil
}

func cachedGH(path, endpoint string) ([]byte, error) {
	if b, err := os.ReadFile(path); err == nil {
		return b, nil
	}
	// exec.Command runs gh directly (no shell), so the endpoint is one argv
	// entry and cannot be reinterpreted.
	b, err := exec.Command("gh", "api", endpoint).Output()
	if err != nil {
		return nil, fmt.Errorf("gh api %s: %w", endpoint, err)
	}
	return b, os.WriteFile(path, b, 0o644)
}
