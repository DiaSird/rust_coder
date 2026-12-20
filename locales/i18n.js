// Language switching shared by the web pages. Texts come from locales/<language>.json.
//
//   <h1 data-i18n="chat.title"></h1>                    sets the text
//   <textarea data-i18n-label="chat.input"></textarea>  sets the aria-label
//   t("chat.loaded", {step: 10})                        text with {step} filled in
let texts = {};
let lang = "en";

function lookup(language, key) {
  return key.split(".").reduce((node, part) => node?.[part], texts[language]);
}

function t(key, values = {}) {
  const text = lookup(lang, key) ?? lookup("en", key) ?? key;
  return text.replace(/\{(\w+)\}/g, (whole, name) => values[name] ?? whole);
}

function translatePage() {
  document.documentElement.lang = lang;
  for (const el of document.querySelectorAll("[data-i18n]")) el.textContent = t(el.dataset.i18n);
  for (const el of document.querySelectorAll("[data-i18n-label]")) {
    el.setAttribute("aria-label", t(el.dataset.i18nLabel));
  }
}

// Fill the language menu, then call `onChange` now and after every switch.
async function setupLanguage(select, onChange) {
  texts = await (await fetch("locales")).json();
  for (const code of Object.keys(texts)) select.add(new Option(texts[code].language, code));

  const wanted = [localStorage.getItem("lang"), navigator.language.slice(0, 2), "en"];
  lang = wanted.find(code => code in texts) ?? Object.keys(texts)[0];
  select.value = lang;

  const apply = () => {
    translatePage();
    onChange();
  };
  select.onchange = () => {
    lang = select.value;
    localStorage.setItem("lang", lang);
    apply();
  };
  apply();
}
