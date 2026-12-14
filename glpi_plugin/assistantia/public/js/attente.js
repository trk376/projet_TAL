/*
 * Barre de progression de l'assistant dans la page d'un ticket (interfaces standard et
 * simplifiée). Interroge ajax/etat.php ; dès que la réponse est publiée, recharge le fil
 * du ticket (ou propose de le faire si l'utilisateur est en train d'écrire).
 */
(function () {
    'use strict';

    var m = window.location.href.match(/ticket\.form\.php\?(?:.*&)?id=(\d+)/i)
        || window.location.pathname.match(/\/Ticket\/(\d+)(?:\/|$)/i);
    if (!m) {
        return;
    }
    var ticketId = m[1];
    var base = (window.CFG_GLPI && window.CFG_GLPI.root_doc) || '';
    var url = base + '/plugins/assistantia/ajax/etat.php?tickets_id=' + ticketId;

    var STATUT_NOUVEAU = 1, STATUT_RESOLU = 5;
    var DELAI_ACTIF = 1000, DELAI_REPOS = 3000;
    var FENETRE_FILE_S = 180;   // ticket « Nouveau » plus récent que ça : en file pour l'assistant

    var dernierVu = null, nbVu = null, actif = false, ecouleBase = 0, recuA = 0, timer = null, anim = null;
    var boite = null, barre = null, texte = null;

    function creer() {
        if (boite) {
            return;
        }
        var style = document.createElement('style');
        style.textContent =
            '#assistantia-boite{border:1px solid rgba(37,125,224,.35);background:rgba(37,125,224,.06);' +
            'border-radius:8px;padding:10px 14px;margin:8px 0 12px;width:100%;font-size:.95em}' +
            '#assistantia-boite.flottant{position:fixed;right:20px;bottom:20px;width:360px;z-index:2000;' +
            'background:#fff;box-shadow:0 4px 16px rgba(0,0,0,.15)}' +
            '#assistantia-piste{height:8px;border-radius:4px;background:rgba(37,125,224,.18);overflow:hidden;margin-top:8px}' +
            '#assistantia-barre{height:100%;width:0;border-radius:4px;background:#257de0;transition:width .9s ease}' +
            '#assistantia-barre.indetermine{width:30%;animation:assistantia-va 1.4s ease-in-out infinite}' +
            '@keyframes assistantia-va{0%{margin-left:-30%}100%{margin-left:100%}}' +
            '#assistantia-boite button{margin-top:8px}';
        document.head.appendChild(style);

        boite = document.createElement('div');
        boite.id = 'assistantia-boite';
        boite.setAttribute('role', 'status');
        boite.setAttribute('aria-live', 'polite');
        texte = document.createElement('div');
        var piste = document.createElement('div');
        piste.id = 'assistantia-piste';
        barre = document.createElement('div');
        barre.id = 'assistantia-barre';
        piste.appendChild(barre);
        boite.appendChild(texte);
        boite.appendChild(piste);

        var fil = document.querySelector('.itil-timeline');
        if (fil) {
            fil.insertBefore(boite, fil.firstChild);
        } else {
            boite.className = 'flottant';
            document.body.appendChild(boite);
        }
    }

    function retirer() {
        if (anim) {
            clearInterval(anim);
            anim = null;
        }
        if (boite) {
            boite.remove();
            boite = null;
        }
    }

    // Progression estimée d'après le temps écoulé (le pipeline ne publie pas ses étapes) :
    // ~60 % à 6 s, ~85 % à 12 s, plafonnée à 95 % jusqu'à la réponse.
    function progression(s) {
        return Math.min(95, 95 * (1 - Math.exp(-s / 6.5)));
    }

    function afficherAnalyse() {
        creer();
        barre.classList.remove('indetermine');
        var s = ecouleBase + (Date.now() - recuA) / 1000;
        barre.style.width = progression(s).toFixed(1) + '%';
        texte.textContent = '⏳ L\'assistant analyse votre demande… (' + Math.round(s) + ' s)';
    }

    function afficherFile() {
        creer();
        barre.classList.add('indetermine');
        texte.textContent = '⏳ Votre demande va être prise en charge par l\'assistant…';
    }

    function enTrainDEcrire() {
        var actifEl = document.activeElement;
        if (actifEl && (actifEl.tagName === 'TEXTAREA' || actifEl.isContentEditable)) {
            return true;
        }
        if (window.tinymce && window.tinymce.editors) {
            for (var i = 0; i < window.tinymce.editors.length; i++) {
                var ed = window.tinymce.editors[i];
                if (ed && ed.getContent && ed.getContent({format: 'text'}).trim() !== '') {
                    return true;
                }
            }
        }
        return false;
    }

    function reponseArrivee() {
        creer();
        if (anim) {
            clearInterval(anim);
            anim = null;
        }
        barre.classList.remove('indetermine');
        barre.style.width = '100%';
        if (enTrainDEcrire()) {
            texte.textContent = '✅ L\'assistant a répondu.';
            if (!boite.querySelector('button')) {
                var b = document.createElement('button');
                b.type = 'button';
                b.className = 'btn btn-sm btn-primary';
                b.textContent = 'Afficher la réponse';
                b.onclick = function () { window.location.reload(); };
                boite.appendChild(b);
            }
        } else {
            texte.textContent = '✅ L\'assistant a répondu, affichage…';
            setTimeout(function () { window.location.reload(); }, 700);
        }
    }

    function planifier(delai) {
        clearTimeout(timer);
        timer = setTimeout(interroger, document.hidden ? Math.max(delai, DELAI_REPOS) : delai);
    }

    function interroger() {
        fetch(url, {credentials: 'same-origin', headers: {'X-Requested-With': 'XMLHttpRequest'}})
            .then(function (r) { return r.ok ? r.json() : null; })
            .then(function (e) {
                if (!e) {
                    planifier(DELAI_REPOS * 3);
                    return;
                }
                var nouveauSuivi = dernierVu !== null && (e.dernier_suivi > dernierVu || e.nb_suivis > nbVu);
                if (e.en_cours) {
                    actif = true;
                    ecouleBase = e.ecoule_s || 0;
                    recuA = Date.now();
                    afficherAnalyse();
                    if (!anim) {
                        anim = setInterval(afficherAnalyse, 250);
                    }
                    // le suivi « en cours » lui-même ne compte pas comme une réponse
                    dernierVu = e.dernier_suivi;
                    nbVu = e.nb_suivis;
                    planifier(DELAI_ACTIF);
                    return;
                }
                if (actif || nouveauSuivi) {
                    actif = false;
                    reponseArrivee();
                    return;
                }
                if (e.statut === STATUT_NOUVEAU && e.nb_suivis === 0 && e.age_ticket_s < FENETRE_FILE_S) {
                    afficherFile();
                } else {
                    retirer();
                }
                dernierVu = e.dernier_suivi;
                nbVu = e.nb_suivis;
                if (e.statut < STATUT_RESOLU) {
                    planifier(boite ? DELAI_ACTIF : DELAI_REPOS);
                }
            })
            .catch(function () { planifier(DELAI_REPOS * 3); });
    }

    document.addEventListener('visibilitychange', function () {
        if (!document.hidden) {
            planifier(0);
        }
    });
    interroger();
})();
