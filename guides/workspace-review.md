# Workspace review

This review applies the supplied Human-Centered Application Design Standard v1.0.0 to the Folio refresh. The comparison baseline is the workspace merged in commit `5701d5c`. The intended user is someone working with a local collection who needs to find a fact, check its source, or discover that the material is insufficient. That audience is inferred from the product’s current use.

## Tasks and acceptance

| Task | What successful completion looks like | Standard checks |
| --- | --- | --- |
| Ask a question | A sample fills the editor without submitting. The user can choose a model and review where the question and passages will be sent. A pending request stays distinct from an answer. | TASK-01, COPY-04, INT-01, INT-03, AI-01 |
| Verify a claim | The citation opens the named file’s exact passage and offers the rest of the indexed document. Closing returns focus to the triggering control. | TASK-03, AI-02, A11Y-01, A11Y-02 |
| Recover and continue | No evidence offers editing. A failed request offers retry with the same text. A failed document expansion leaves the original citation available. Switching views preserves drafts and pending work in the tab. | INT-04, INT-05, INT-08, AI-04, AI-06 |
| Find and read a document | Filename filtering shows a match count or a clear-search action. Reading remains available in lexical mode without an API key. Empty collections explain how to add a file. | INT-06, VIS-06, A11Y-05 |
| Navigate on a narrow screen | The interface reflows. Keyboard users can enter and exit navigation and source dialogs, and focus remains visible in forced colors. | VIS-05, A11Y-02, A11Y-03, A11Y-04 |

## Design decisions

- Put the composer before the sample actions. Remove the introductory illustration, repeated page labels, and retrieval badge. Surface data handling at the point of submission and leave model configuration in the operations guide.
- Use graphite navigation, neutral surfaces, and blue for the primary action, links and focus. Use text to distinguish pending, insufficient evidence and failure.
- Keep claim citations beside their claims. The latest answer also has a source list. Multiple passages can share a filename, so each reference includes its locator.
- Keep conversations and drafts in the current tab. The service completes a submitted request even when the user switches views, and the response stays with the original question.

## Reproduce the walkthrough

Use the two shipped repair café files and the production build in the [quick start](../README.md#quick-start). For an answer-path check without a provider request, run the app against a controlled model response with the same claim structure and source IDs as the real endpoint. The [backend tests](../tests/test_app.py) show how to supply a provider fixture to `create_app`.

1. On the Ask screen, select the orange-bin sample. Confirm the editor contains the question and that no answer request starts until submission. Submit and open the citation.
2. Confirm the cited passage gives **RC-17**. Open the rest of the document. Simulate a failed document request and confirm the cited passage stays visible while **Reload passages** is offered.
3. Ask “Which constellations are visible from Antarctica?” Choose **Edit question** after the insufficient-evidence response. Confirm the original wording is in the editor and that a separate draft survives the revision.
4. Simulate an answer request failure, retry, and visit the library while it is pending. Filter the documents, open one, and return to the original conversation. Confirm the answer lands there.
5. Repeat navigation and document reading at 320 CSS pixels. Check keyboard focus with Tab, Shift+Tab and Escape. Increase the root text size to 200% and check for horizontal overflow. Check the selected and focused controls in forced colors.
6. Launch lexical mode without a key, then repeat with an empty known directory. Check that the setup or empty state explains the next step before enabling answers.

The Chromium walkthrough passed at 1,600 and 320 CSS pixels using the shipped collection, a delayed answer fixture, and injected request failures. The checks confirmed one request after a double submission, focus restoration after closing a source, visible focus in forced colors, and no horizontal overflow at 200% text size on the desktop layout. The run did not measure model accuracy, screen-reader output, cross-browser behavior, or usability with representative readers.

## Mobile screenshot

At 320 CSS pixels, the question field and sample questions fit in a single column. The navigation menu opens from the header.

![Folio’s mobile question editor with Ollama selected and a disclosure that identifies the local destination](assets/folio-mobile.png)
