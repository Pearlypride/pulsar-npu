// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// Classic script (loaded synchronously in <head>, before every other script): it defines
// window.PULSAR_I18N; modules take {t, fmt, ...} from there.
//
// Two languages for the Lab (RU / EN). Every visible string goes through t(key, params);
// dictionaries live in /static/i18n/<module>.js and register themselves with register().
// Numbers, dates and durations follow the language (Intl). The language comes from ?lang=,
// else from localStorage, else Russian; switching reloads the page (all views re-render
// from scratch, nothing is left half-translated).
(function () {
"use strict";
const LANGS = ["ru", "en"];
const DICT = {ru: {}, en: {}};

function detect() {
  const q = /[?&]lang=(ru|en)\b/.exec(location.search);
  if (q) return q[1];
  try { const s = localStorage.getItem("pulsar-lab-lang"); if (LANGS.includes(s)) return s; } catch (e) { /* private mode */ }
  return "ru";
}
let lang = detect();
document.documentElement.lang = lang;
document.documentElement.dataset.lang = lang;

const getLang = () => lang;
const locale = () => (lang === "en" ? "en-US" : "ru-RU");

function register(dicts) {
  for (const l of LANGS) Object.assign(DICT[l], dicts[l] || {});
}

// t("key", {n: 3}) -> the string in the current language with {n} replaced; a missing EN
// string falls back to RU (and is reported once in the console in engineer mode).
const missing = new Set();
function t(key, p = {}) {
  let s = DICT[lang][key];
  if (s == null) {
    s = DICT.ru[key];
    if (lang !== "ru" && !missing.has(key)) { missing.add(key); if (document.body?.classList.contains("eng")) console.warn("i18n: no EN for", key); }
  }
  if (s == null) return key;
  if (typeof s === "function") return s(p);
  return s.replace(/\{(\w+)\}/g, (m, k) => (p[k] ?? m));
}

// Plural forms: tp("runs", n) looks up runs_one / runs_few / runs_many / runs_other.
const PR = {ru: new Intl.PluralRules("ru-RU"), en: new Intl.PluralRules("en-US")};
function tp(key, n, p = {}) {
  const f = PR[lang].select(Math.abs(Number(n)) || 0);
  const k = `${key}_${f}`;
  return t(DICT[lang][k] != null || DICT.ru[k] != null ? k : `${key}_other`, {n: fmt(n), ...p});
}

function fmt(n, d = 0) {
  if (n == null || Number.isNaN(Number(n))) return "—";
  return Number(n).toLocaleString(locale(), {maximumFractionDigits: d});
}
function fmtFixed(n, d) {
  if (n == null) return "—";
  return Number(n).toLocaleString(locale(), {minimumFractionDigits: d, maximumFractionDigits: d});
}
function fmtDate(sec, opts = {}) { return new Date(sec * 1000).toLocaleDateString(locale(), opts); }
function fmtDateTime(sec) { return new Date(sec * 1000).toLocaleString(locale()); }
function fmtTime(sec) { return new Date(sec * 1000).toLocaleTimeString(locale()); }

// "5 s", "3 min", "1.4 h"
function dur(s) {
  if (s == null || Number.isNaN(s)) return "—";
  if (s < 120) return t("u.sec", {n: fmt(Math.round(s))});
  if (s < 7200) return t("u.min", {n: fmt(Math.round(s / 60))});
  return t("u.hour", {n: fmtFixed(s / 3600, 1)});
}
// "12 s ago", "3 min ago", "2.5 h ago", else a date
function ago(sec) {
  if (!sec) return "—";
  const s = Math.max(0, Date.now() / 1000 - sec);
  if (s < 90) return t("u.ago_sec", {n: fmt(Math.round(s))});
  if (s < 5400) return t("u.ago_min", {n: fmt(Math.round(s / 60))});
  if (s < 172800) return t("u.ago_hour", {n: fmtFixed(s / 3600, 1)});
  return fmtDate(sec);
}

function setLang(l) {
  if (!LANGS.includes(l) || l === lang) return;
  try { localStorage.setItem("pulsar-lab-lang", l); } catch (e) { /* ignore */ }
  const u = new URL(location.href);
  u.searchParams.delete("lang");
  if (l !== "ru") u.searchParams.set("lang", l);
  location.replace(u.toString());
}

// Static markup: data-i18n="key" (text), data-i18n-title, data-i18n-tip (the (i) badges),
// data-i18n-aria, data-i18n-html (trusted dictionary HTML only).
function apply(root = document) {
  root.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  root.querySelectorAll("[data-i18n-html]").forEach((el) => { el.innerHTML = t(el.dataset.i18nHtml); });
  root.querySelectorAll("[data-i18n-title]").forEach((el) => { el.title = t(el.dataset.i18nTitle); });
  root.querySelectorAll("[data-i18n-tip]").forEach((el) => { el.dataset.tip = t(el.dataset.i18nTip); });
  root.querySelectorAll("[data-i18n-aria]").forEach((el) => { el.setAttribute("aria-label", t(el.dataset.i18nAria)); });
}

register({
  ru: {
    "u.sec": "{n} с", "u.min": "{n} мин", "u.hour": "{n} ч",
    "u.ago_sec": "{n} с назад", "u.ago_min": "{n} мин назад", "u.ago_hour": "{n} ч назад",
    "lang.switch": "Язык интерфейса", "lang.ru": "RU", "lang.en": "EN",
  },
  en: {
    "u.sec": "{n} s", "u.min": "{n} min", "u.hour": "{n} h",
    "u.ago_sec": "{n} s ago", "u.ago_min": "{n} min ago", "u.ago_hour": "{n} h ago",
    "lang.switch": "Interface language", "lang.ru": "RU", "lang.en": "EN",
  },
});

// For the classic (non-module) script in index.html.
window.PULSAR_I18N = {LANGS, t, tp, fmt, fmtFixed, fmtDate, fmtDateTime, fmtTime, dur, ago, getLang, locale, setLang, apply, register};
})();
