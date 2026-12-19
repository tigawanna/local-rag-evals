// Command prepare builds the shared datasets under ../data/ as corpus JSONL:
//
//	go run ./cmd/prepare -set scifact     BEIR SciFact (downloaded, test split)
//	go run ./cmd/prepare -set synthetic   resume/job/cover-letter rows + distractors
//	go run ./cmd/prepare -set repos       public GitHub READMEs (needs `gh` auth)
//
// Downloads land in ../data/raw/<set>/ and are only parsed, never executed.
package main

import (
	"flag"
	"fmt"
	"os"
)

func main() {
	set := flag.String("set", "all", "scifact | synthetic | repos | all")
	dataDir := flag.String("data", "../data", "data folder")
	flag.Parse()
	steps := map[string]func(string) error{
		"scifact":   prepareSciFact,
		"synthetic": prepareSynthetic,
		"repos":     prepareRepos,
	}
	order := []string{"scifact", "synthetic", "repos"}
	if *set != "all" {
		if _, ok := steps[*set]; !ok {
			fmt.Fprintln(os.Stderr, "unknown set", *set)
			os.Exit(2)
		}
		order = []string{*set}
	}
	for _, name := range order {
		if err := steps[name](*dataDir); err != nil {
			fmt.Fprintf(os.Stderr, "prepare %s: %v\n", name, err)
			os.Exit(1)
		}
	}
}
