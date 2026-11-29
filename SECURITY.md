# Security

## Handling documents and API keys

Folio serves its workspace and JSON API on the loopback address. Anyone with access to the service can browse the loaded documents and ask questions using the configured models. Keep private collections in a directory outside the checkout and limit file access to the people who need it.

The default lexical search reads and ranks passages locally. Folio sends the current question and selected evidence, including relative filenames and locators, to the selected provider. Hybrid retrieval also sends uncached passages at startup and search queries to the configured OpenAI embeddings endpoint.

Folio keeps drafts and transcripts in page memory. Refreshing or closing the tab clears that state. With cloud models, provider-side handling follows the API project’s data controls. With Ollama, Folio connects over loopback and checks for remote-model metadata. Use local-only Ollama and lexical retrieval to keep the workflow on the computer. [Local provider setup](guides/operations.md#run-with-local-ollama)

Supply provider keys through the server process’s environment or its ignored `.env.local` file. Keep credentials out of frontend variables, source files, documents and bug reports. Keep the hybrid embedding cache private and clear it when retiring a sensitive collection. If a key is exposed, revoke it and issue a replacement. Retrieved text can contain misleading instructions, so verify material claims against the original source before acting on an answer.

## Reporting a vulnerability

Open the repository’s [security page](https://github.com/otey247/Custom-Knowledge-ChatGPT/security). If GitHub offers **Report a vulnerability**, send the affected revision, observed behavior, and impact through that private form. Otherwise, open a public issue asking the maintainer for a private reporting channel. Keep the technical details, credentials and private documents out of that request. [GitHub’s private reporting guide](https://docs.github.com/en/code-security/how-tos/report-and-fix-vulnerabilities/report-privately)
