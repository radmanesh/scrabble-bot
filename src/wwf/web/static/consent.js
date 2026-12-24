// The consent banner (Silktide Consent Manager, in vendor/silktide). Google Analytics is asked
// for only after the visitor accepts; until then nothing leaves this site.
"use strict";
(function () {
  const gaId = document.currentScript.dataset.gaId;
  const manager = window.silktideConsentManager;
  if (!gaId || !manager) return;

  const ANALYTICS_KEY = "stcm.consent.analytics";
  const TRACKING_COOKIE = /^(_ga|_ga_.+|_gid)$/;
  // The wording and colours follow the banner as customised on silktide.com.
  const description = "<p>We use cookies on our site to enhance your user experience and " +
    "analyze our traffic.</p>";
  let granted = false;
  let configured = false;
  let scrollY = 0;
  let pinned = false;

  function deleteTrackingCookies() {
    const labels = location.hostname.split(".");
    const domains = [""].concat(labels.map((_, i) => "; domain=." + labels.slice(i).join(".")));
    for (const pair of document.cookie.split("; ")) {
      const name = pair.split("=")[0];
      if (!TRACKING_COOKIE.test(name)) continue;
      for (const domain of domains) {
        document.cookie = name + "=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/" + domain;
      }
    }
  }

  // Consent can be withdrawn in another tab; a reload is the only way to unload the tracker.
  function reloadIfWithdrawn() {
    if (!granted) return;
    let stored = null;
    try { stored = localStorage.getItem(ANALYTICS_KEY); } catch (e) { /* no storage, no consent */ }
    if (stored !== "true") location.reload();
  }

  // This only queues commands; gtag.js itself is added by Silktide after the visitor accepts.
  window.dataLayer = window.dataLayer || [];
  window.gtag = function () { window.dataLayer.push(arguments); };
  window.gtag("consent", "default", {
    ad_storage: "denied",
    ad_user_data: "denied",
    ad_personalization: "denied",
    analytics_storage: "denied",
  });

  manager.init({
    consentTypes: [
      {
        id: "essential",
        label: "Essential",
        description: "<p>These cookies are necessary for the website to function properly and " +
          "cannot be switched off. They help with things like setting your privacy preferences.</p>",
        required: true,
      },
      {
        id: "analytics",
        label: "Analytics",
        description: "<p>These cookies help us improve the site by tracking which pages are most " +
          "popular and how visitors move around the site.</p>",
        defaultValue: false,
        gtag: "analytics_storage",
        scripts: [{ url: "https://www.googletagmanager.com/gtag/js?id=" + gaId, load: "async" }],
        onAccept: function () {
          granted = true;
          // Later, so that Silktide's "granted" update is queued before the first hit.
          setTimeout(function () {
            if (configured) return;
            configured = true;
            window.gtag("js", new Date());
            // Game addresses hold a game's id, so every game page is reported as one page.
            const path = location.pathname.replace(/^\/game\/[^/]+/, "/game/_");
            window.gtag("config", gaId, {
              page_location: location.origin + path,
              page_referrer: "",
            });
          }, 0);
        },
        onReject: deleteTrackingCookies,
      },
    ],
    prompt: { position: "bottomRight" },
    // Silktide pins the body while its settings window is open, which loses the scroll position.
    onPreferencesOpen: function () {
      pinned = true;
      document.body.style.top = "-" + scrollY + "px";
    },
    onPreferencesClose: function () {
      if (!pinned) return;
      pinned = false;
      document.body.style.top = "";
      window.scrollTo({ top: scrollY, behavior: "instant" });
    },
    text: {
      prompt: {
        accessibleLabel: "Cookie consent",
        description: description,
        acceptAllButtonText: "Accept all",
        acceptAllButtonAccessibleLabel: "Accept all cookies",
        rejectNonEssentialButtonText: "Reject non-essential",
        rejectNonEssentialButtonAccessibleLabel: "Reject all non-essential cookies",
        preferencesButtonText: "Preferences",
        preferencesButtonAccessibleLabel: "Toggle preferences",
      },
      preferences: {
        title: "Customize your cookie preferences",
        description: "<p>We respect your right to privacy. You can choose not to allow some types " +
          "of cookies. Your cookie preferences will apply across our website.</p>",
        saveButtonText: "Save and close",
        saveButtonAccessibleLabel: "Save your cookie preferences",
      },
    },
  });

  window.addEventListener("storage", function (event) {
    if (event.key === null || event.key === ANALYTICS_KEY) reloadIfWithdrawn();
  });
  window.addEventListener("pageshow", function (event) {
    if (event.persisted) reloadIfWithdrawn();
  });
  window.addEventListener("scroll", function () {
    if (document.body.style.position !== "fixed") scrollY = window.scrollY;
  }, { passive: true });

  const link = document.getElementById("cookie-settings");
  if (link) {
    link.hidden = false;
    link.addEventListener("click", function () {
      const instance = manager.getInstance();
      if (instance) instance.toggleModal(true);
    });
  }
})();
