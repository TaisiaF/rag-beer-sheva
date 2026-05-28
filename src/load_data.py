from data.places_data import places_data


def load_documents():
    docs = []

    for place in places_data:
        text = f"""
        שם: {place['name']}
        תיאור: {place['description']}
        קטגוריה: {place['category']}
        """

        docs.append({
            "id": str(place["id"]),
            "text": text,
            "metadata": place
        })

    return docs