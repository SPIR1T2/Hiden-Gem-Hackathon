def build_recommendations(game: dict, top_negative: list[dict]) -> list[dict]:
    recs = []

    wishlists = game.get("Добавления в список желаемого (тыс.)")
    views = game.get("Просмотры трейлера (тыс.)")
    langs = game.get("Количество поддерживаемых языков")
    price = game.get("Цена в долларах")
    multi = game.get("Многопользовательский режим")
    early_access = game.get("Ранний доступ")
    controller = game.get("Поддержка контроллеров")

    neg_map = {item["feature"]: item["shap_value"] for item in top_negative}

    if wishlists is not None and float(wishlists) < 20:
        recs.append({
            "priority": "high",
            "feature": "Добавления в список желаемого (тыс.)",
            "text": "Усилить сбор вишлистов перед релизом (ориентир — от 20–30 тыс.)",
            "reason": f"Сейчас {wishlists:.1f} тыс. — это главный драйвер хитов в модели",
            "source": "shap" if "Добавления в список желаемого (тыс.)" in neg_map else "rule",
            "shap_value": neg_map.get("Добавления в список желаемого (тыс.)"),
        })

    if views is not None and float(views) < 50:
        recs.append({
            "priority": "high",
            "feature": "Просмотры трейлера (тыс.)",
            "text": "Увеличить медийный охват трейлера (фестивали Steam, стримеры)",
            "reason": f"Охват {views:.1f} тыс. просмотров ограничивает органический трафик",
            "source": "shap" if "Просмотры трейлера (тыс.)" in neg_map else "rule",
            "shap_value": neg_map.get("Просмотры трейлера (тыс.)"),
        })

    if price is not None and float(price) > 29.99:
        recs.append({
            "priority": "medium",
            "feature": "Цена в долларах",
            "text": "Пересмотреть ценовой тир в сторону $19.99–$24.99",
            "reason": f"Текущая цена ${price:.2f} повышает порог входа для новой аудитории",
            "source": "shap" if "Цена в долларах" in neg_map else "rule",
            "shap_value": neg_map.get("Цена в долларах"),
        })

    if langs is not None and int(langs) < 10:
        recs.append({
            "priority": "medium",
            "feature": "Количество поддерживаемых языков",
            "text": "Рассмотреть расширение локализации до 10–12 языков",
            "reason": f"Поддерживается {int(langs)} яз. — локализация открывает рынки Азии и ЕС",
            "source": "shap" if "Количество поддерживаемых языков" in neg_map else "rule",
            "shap_value": neg_map.get("Количество поддерживаемых языков"),
        })

    if multi == 0:
        recs.append({
            "priority": "low",
            "feature": "Многопользовательский режим",
            "text": "Оценить добавление кооператива или асинхронных сетевых функций",
            "reason": "Игры с мультиплеером показывают более высокую виральность",
            "source": "shap" if "Многопользовательский режим" in neg_map else "rule",
            "shap_value": neg_map.get("Многопользовательский режим"),
        })

    if early_access == 1 and wishlists is not None and float(wishlists) < 20:
        recs.append({
            "priority": "medium",
            "feature": "Ранний доступ",
            "text": "Накопить базу комьюнити до выхода в Early Access",
            "reason": "Ранний доступ с малым числом вишлистов часто снижает стартовые оценки",
            "source": "rule",
            "shap_value": neg_map.get("Ранний доступ"),
        })

    if controller == 0:
        recs.append({
            "priority": "low",
            "feature": "Поддержка контроллеров",
            "text": "Добавить полную поддержку геймпадов (актуально для Steam Deck)",
            "reason": "Расширяет совместимость с портативными ПК и гостиными сетапами",
            "source": "rule",
            "shap_value": neg_map.get("Поддержка контроллеров"),
        })

    priority_order = {"high": 0, "medium": 1, "low": 2}
    recs.sort(key=lambda r: priority_order.get(r["priority"], 3))
    return recs