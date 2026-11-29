# Security

## Handling documents and API keys

Folio serves its workspace and JSON API on the loopback address. Anyone with access to the service can browse the loaded documents and, when a server key is configured, ask questions using that key. Keep private collections in a directory outside the checkout and limit file access to the people who need it.

The default lexical search reads and ranks passages locally. Answer generation sends the current question and selected evidence, including relative filenames and locators, to the OpenAI API. Hybrid retrieval also sends uncached passages at startup and search queries for embedding. Read the disclosure above the question field before submitting from a sensitive collection.

Folio keeps drafts and conversation transcripts in page memory. Refreshing or closing the tab clears that state. Provider-side handling follows the API project’s data controls. [OpenAI data controls](https://developers.openai.com/api/docs/guides/your-data)

Supply `OPENAI_API_KEY` through the server process’s environment or its ignored `.env.local` file. Keep credentials out of frontend variables, source files, documents and bug reports. Keep the hybrid embedding cache private and clear it when retiring a sensitive collection. If a key is exposed, revoke it and issue a replacement. Retrieved text can contain misleading instructions, so verify material claims against the original source before acting on an answer.

## Reporting a vulnerability

Open the repository’s [security page](https://github.com/otey247/Custom-Knowledge-ChatGPT/security). If GitHub offers **Report a vulnerability**, send the affected revision, observed behavior, and impact through that private form. Otherwise, open a public issue asking the maintainer for a private reporting channel. Keep the technical details, credentials and private documents out of that request. [GitHub’s private reporting guide](https://docs.github.com/en/code-security/how-tos/report-and-fix-vulnerabilities/report-privately)
