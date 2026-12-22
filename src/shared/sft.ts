/** The renderer sends only the selected catalog ID, never a URL or path. */
export const SFT_CATALOG: readonly { id: string; title: string; description: string; download?: boolean }[] = [
  { id: "ultrachat-small", title: "UltraChat · 1,000 conversations", download: true,
    description: "Download 1.9 MB · Hugging Face H4 · MIT. A sample of everyday questions and answers." },
  { id: "ultrachat-medium", title: "UltraChat · 10,000 conversations", download: true,
    description: "Download 19.2 MB · Hugging Face H4 · MIT. Includes the smaller sample." },
  { id: "studio-tools", title: "Omni Studio tools",
    description: "Match requests to Studio's learning, fact-checking, file and utility actions. No tools are run." },
  { id: "studio-learning", title: "Learning in Omni Studio",
    description: "Explain learning progress, selected material, task controls and evidence." },
  { id: "instructions", title: "Following instructions",
    description: "Practice concise answers, exact formatting, text editing and structured extraction." },
  { id: "reasoning", title: "Everyday reasoning",
    description: "Work through quantities, time, comparisons and incomplete information." }
];

/** Original prompt/reply pairs. Studio tool-routing examples come from the
 * existing declared capability packs in Main, not from live tool traffic. */
export const SFT_EXAMPLES: Readonly<Record<string, readonly [string, string][]>> = {
  "studio-learning": [
    ["Studio says my learning task is queued. Has it finished?", "No. Queued means Studio accepted the task. Check its progress and completion status before relying on the result."],
    ["I want to continue a paused Learn task. Do I need to add the dataset again?", "Resume the saved task. It keeps its place in the source, so you don't need to create another task."],
    ["Does stopping a learning task undo what it already learned?", "No. Stop ends further processing. Changes already learned remain."],
    ["Can I give Learn a folder by typing its path?", "Choose the folder in the file picker so Studio can use the files you selected. Typing a path alone doesn't grant access."],
    ["Does attaching an image to a chat start dataset training?", "No. A task attachment gives the current task access to the image. Use Learn to add training material."],
    ["A fact-check found conflicting sources. What should I check first?", "Compare the dates and versions each source covers. If they describe different versions, narrow the claim before drawing a conclusion."],
    ["What if a fact-check has too little evidence?", "Mark the claim undetermined and say what evidence is missing. A lack of evidence isn't proof the claim is false."],
    ["What does a tool example in Studio teach?", "It illustrates a request and a possible tool action. It grants no permission and doesn't show that the action ran."]
  ],
  instructions: [
    ["Return only the city: 18 Oak Road, Bristol, UK.", "Bristol"],
    ["Sort these words alphabetically, one per line: pear, apple, plum.", "apple\npear\nplum"],
    ["Make this sentence active: The tickets were checked by Sam.", "Sam checked the tickets."],
    ["Rewrite more simply: We are unable to proceed until such time as the files arrive.", "We need the files before we can continue."],
    ["Extract the item and quantity as JSON only: Send three chairs.", '{"item":"chairs","quantity":3}'],
    ["Turn 'Ava paid 5 and Leo paid 8' into CSV with headers name,paid.", "name,paid\nAva,5\nLeo,8"],
    ["Summarize in five words: The library will reopen next Monday after major repairs.", "The library reopens next Monday."],
    ["Translate 'Thank you for your help' into Spanish. No explanation.", "Gracias por tu ayuda."],
    ["Keep the numbers and remove duplicates in their original order: 7, 2, 7, 8, 2.", "7, 2, 8"],
    ["Ask one question to clarify: Book a table tonight.", "How many people will be dining?"]
  ],
  reasoning: [
    ["A train leaves at 09:45 and travels for 80 minutes. When does it arrive?", "11:05. One hour takes it to 10:45, then 20 minutes takes it to 11:05."],
    ["A recipe uses 300 g of flour for four servings. How much for six?", "450 g. Each serving takes 75 g, and 6 × 75 = 450."],
    ["Which costs less per pen: three for $6 or five for $9?", "Five for $9 costs $1.80 per pen, compared with $2 per pen for three."],
    ["I have 19 photos and each page holds 4. How many pages do I need?", "Five pages. Four pages hold 16 photos, leaving three for the last page."],
    ["A price drops from 80 to 60. What is the percentage decrease?", "25%. Divide the decrease of 20 by the original price of 80."],
    ["Mira finishes before Jo, who finishes before Lee. Who finishes last?", "Lee finishes last. Both Mira and Jo finish before Lee."],
    ["A bag has 2 red and 6 blue marbles. What is the chance of drawing red at random?", "2 out of 8, or 25%."],
    ["I drove 120 km. What was my average speed?", "How long did the drive take? Average speed is distance divided by elapsed time."],
    ["If every rose is a flower, is every flower a rose?", "No. A tulip is a flower but not a rose."],
    ["Does a higher number of rainy days prove that more rain fell?", "No. You need rainfall totals. Many light showers can deliver less water than one heavy storm."]
  ]
};
